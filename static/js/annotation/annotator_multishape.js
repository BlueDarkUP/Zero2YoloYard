// MultiShapeAnnotator — BBox / Polygon / Polyline / Points / Ellipse / Cuboid3D (Dedicated + Mixed Dual-Track)
class MultiShapeAnnotator {
    constructor(core, options = {}) {
        this.core = core;
        this.allowedTools = Array.isArray(options.allowedTools) && options.allowedTools.length > 0
            ? options.allowedTools.slice()
            : null;
        this.isDedicatedMode = Boolean(this.allowedTools);
        this.tool = options.defaultTool || (this.allowedTools ? this.allowedTools[0] : 'bbox');
        this.polygonPoints = [];
        this.polylinePoints = [];
        this.pointsBuffer = [];
        this.startPoint = null;
        this.previewBox = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.drag = null;
        this.hoverPoint = null;

        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if (window.__z2yCKeyPressed && String(e.key || '').toLowerCase() === 'c') return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible') || $('#pose-schema-modal').length) return;
            if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                this.finishCurrent(true);
            } else if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                this.cancelCurrent();
            } else if ((e.key === 'Delete' || e.key === 'Backspace') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.core.selectedObjectId) {
                    e.preventDefault();
                    this.deleteSelected();
                }
            } else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
                const toolKeys = { b: 'bbox', p: 'polygon', l: 'polyline', c: 'points', e: 'ellipse', k: 'cuboid', v: 'select' };
                const key = String(e.key || '').toLowerCase();
                const targetTool = toolKeys[key];
                if (targetTool) {
                    if (this.allowedTools && !this.allowedTools.includes(targetTool)) return;
                    e.preventDefault();
                    this.setTool(targetTool);
                }
            }
        });
    }

    px(screenPx) {
        if (this.core && typeof this.core.screenToCanvasPx === 'function') {
            return this.core.screenToCanvasPx(screenPx);
        }
        return Math.max(0.5, screenPx / (this.core.zoom || 1.0));
    }

    setTool(tool) {
        if (!tool) return;
        if (this.allowedTools && !this.allowedTools.includes(tool)) {
            tool = this.allowedTools[0];
        }
        this.cancelCurrent();
        this.tool = tool;
        $('.shape-tool-btn').removeClass('active btn-primary text-white').addClass('btn-outline-secondary');
        $(`.shape-tool-btn[data-tool="${tool}"]`).removeClass('btn-outline-secondary').addClass('active btn-primary text-white');
        if (typeof window.showToast === 'function') {
            const hints = {
                bbox: 'Drag to draw a bounding box',
                polygon: 'Click vertices, then Enter / right-click to close',
                polyline: 'Click points, then Enter / right-click to finish',
                points: 'Click to add counting points, Enter to finish the set',
                ellipse: 'Drag to draw an ellipse',
                cuboid: 'Drag the front face to create a 3D cuboid',
                select: 'Click an object to select / drag to move'
            };
            window.showToast(`TOOL: ${tool.toUpperCase()} — ${hints[tool] || ''}`, 2200);
        }
        this.core.render();
    }

    getSelectedClass() {
        if (this.core.selectedClass) return this.core.selectedClass;
        if (typeof window.activeClass !== 'undefined' && window.activeClass) return window.activeClass;
        const activeLi = $('#class-list li.active');
        if (activeLi.length) {
            const cls = activeLi.data('class-name');
            if (cls) { this.core.selectedClass = cls; return cls; }
        }
        return null;
    }

    requireClass() {
        const cls = this.getSelectedClass();
        if (!cls) {
            if (typeof window.showToast === 'function') window.showToast('Select a class in the left panel first.', 2500);
            else window.sysAlert('Select a class in the left panel first.', 'warning');
            return null;
        }
        return cls;
    }

    newObject(type, label, geometry) {
        const obj = {
            id: `${type}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            type: type,
            label: label,
            z_order: this.core.nextZOrder(),
            attributes: {},
            occluded: false
        };
        return Object.assign(obj, geometry || {});
    }

    finishCurrent(force = false) {
        const cls = this.requireClass();
        if (!cls) return;
        if (this.polygonPoints.length >= 3) {
            const obj = this.newObject('polygon', cls, { points: this.polygonPoints.map(p => [p[0], p[1]]), polygon: this.polygonPoints.map(p => [p[0], p[1]]) });
            this.commit(obj);
            this.polygonPoints = [];
        } else if (this.polylinePoints.length >= 2) {
            const obj = this.newObject('polyline', cls, { points: this.polylinePoints.map(p => [p[0], p[1]]) });
            this.commit(obj);
            this.polylinePoints = [];
        } else if (this.pointsBuffer.length >= 1) {
            const pts = this.pointsBuffer.map(p => [p[0], p[1]]);
            const obj = this.newObject('points', cls, { points: pts, point_count: pts.length });
            this.commit(obj);
            this.pointsBuffer = [];
        } else if (this.pendingObject) {
            this.commit(this.pendingObject);
            this.pendingObject = null;
        }
        this.startPoint = null;
        this.previewBox = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.core.render();
    }

    commit(obj) {
        this.core.annotations.objects.push(obj);
        this.core.selectedObjectId = obj.id;
        this.core.saveAnnotations();
        this.core.updateSidebarList();
        if (typeof window.showToast === 'function') {
            const count = obj.type === 'points' ? ` (${(obj.points || []).length} points)` : '';
            window.showToast(`Added ${obj.type.toUpperCase()} [${obj.label}]${count}`, 1400);
        }
    }

    cancelCurrent() {
        this.polygonPoints = [];
        this.polylinePoints = [];
        this.pointsBuffer = [];
        this.startPoint = null;
        this.previewBox = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.pendingObject = null;
        if (this.core) this.core.render();
    }

    deleteSelected() {
        const idx = this.core.annotations.objects.findIndex(o => o.id === this.core.selectedObjectId);
        if (idx >= 0) {
            this.core.annotations.objects.splice(idx, 1);
            this.core.selectedObjectId = null;
            this.core.saveAnnotations();
            this.core.updateSidebarList();
            this.core.render();
        }
    }

    objectBBox(obj) {
        if (obj.bbox && obj.bbox.length === 4) return obj.bbox.map(Number);
        if (obj.type === 'ellipse' && obj.ellipse) {
            const cx = +obj.ellipse.cx || 0, cy = +obj.ellipse.cy || 0;
            const rx = +obj.ellipse.rx || 0, ry = +obj.ellipse.ry || 0;
            const t = (obj.ellipse.rotation || 0) * Math.PI / 180;
            const ex = Math.sqrt((rx * Math.cos(t)) ** 2 + (ry * Math.sin(t)) ** 2);
            const ey = Math.sqrt((rx * Math.sin(t)) ** 2 + (ry * Math.cos(t)) ** 2);
            return [cx - ex, cy - ey, cx + ex, cy + ey];
        }
        if (obj.points && obj.points.length) {
            const xs = obj.points.map(p => +p[0]), ys = obj.points.map(p => +p[1]);
            return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
        }
        if (obj.keypoints && obj.keypoints.length) {
            const xs = obj.keypoints.map(p => +p.x), ys = obj.keypoints.map(p => +p.y);
            return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
        }
        return null;
    }

    hitTest(pt) {
        const objects = this.core.getSortedObjects().slice().reverse();
        for (const obj of objects) {
            const bbox = this.objectBBox(obj);
            if (!bbox) continue;
            const pad = this.px(3);
            const inBBox = pt.x >= bbox[0] - pad && pt.x <= bbox[2] + pad && pt.y >= bbox[1] - pad && pt.y <= bbox[3] + pad;
            if (!inBBox) continue;
            if (obj.type === 'polygon' && obj.points && obj.points.length >= 3) {
                if (this.pointInPolygon(pt, obj.points)) return obj;
            } else if (obj.type === 'polyline' && obj.points) {
                if (this.distanceToPolyline(pt, obj.points) <= this.px(7)) return obj;
            } else if (obj.type === 'points' && obj.points) {
                for (const p of obj.points) {
                    if (Math.hypot(pt.x - p[0], pt.y - p[1]) <= this.px(10)) return obj;
                }
            } else if (obj.type === 'ellipse' && obj.ellipse) {
                return obj;
            } else if (obj.type === 'cuboid' || obj.type === 'obb' || obj.type === 'bbox' || obj.type === 'keypoint') {
                return obj;
            }
        }
        return null;
    }

    pointInPolygon(pt, poly) {
        let inside = false;
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
            const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
            const intersect = ((yi > pt.y) !== (yj > pt.y)) &&
                (pt.x < (xj - xi) * (pt.y - yi) / ((yj - yi) || 1e-9) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    distanceToPolyline(pt, points) {
        let best = Infinity;
        for (let i = 1; i < points.length; i++) {
            best = Math.min(best, this.distanceToSegment(pt, points[i - 1], points[i]));
        }
        return best;
    }

    distanceToSegment(pt, a, b) {
        const ax = +a[0], ay = +a[1], bx = +b[0], by = +b[1];
        const dx = bx - ax, dy = by - ay;
        const len2 = dx * dx + dy * dy;
        let t = len2 ? ((pt.x - ax) * dx + (pt.y - ay) * dy) / len2 : 0;
        t = Math.max(0, Math.min(1, t));
        return Math.hypot(pt.x - (ax + t * dx), pt.y - (ay + t * dy));
    }

    getObjectHandles(obj) {
        if (!obj) return [];
        const handles = [];
        if (obj.type === 'bbox' && obj.bbox) {
            const minX = Math.min(obj.bbox[0], obj.bbox[2]);
            const maxX = Math.max(obj.bbox[0], obj.bbox[2]);
            const minY = Math.min(obj.bbox[1], obj.bbox[3]);
            const maxY = Math.max(obj.bbox[1], obj.bbox[3]);
            const midX = (minX + maxX) / 2;
            const midY = (minY + maxY) / 2;
            handles.push(
                { key: 'tl', x: minX, y: minY, cursor: 'nwse-resize' },
                { key: 'tr', x: maxX, y: minY, cursor: 'nesw-resize' },
                { key: 'br', x: maxX, y: maxY, cursor: 'nwse-resize' },
                { key: 'bl', x: minX, y: maxY, cursor: 'nesw-resize' }
            );
            if (maxX - minX >= 20 && maxY - minY >= 20) {
                handles.push(
                    { key: 'tm', x: midX, y: minY, cursor: 'ns-resize' },
                    { key: 'bm', x: midX, y: maxY, cursor: 'ns-resize' },
                    { key: 'lm', x: minX, y: midY, cursor: 'ew-resize' },
                    { key: 'rm', x: maxX, y: midY, cursor: 'ew-resize' }
                );
            }
        } else if ((obj.type === 'polygon' || obj.type === 'polyline') && Array.isArray(obj.points)) {
            obj.points.forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'crosshair' });
            });
        } else if (obj.type === 'points' && Array.isArray(obj.points)) {
            obj.points.forEach((p, i) => {
                handles.push({ key: `point_${i}`, index: i, x: p[0], y: p[1], cursor: 'move' });
            });
        } else if (obj.type === 'ellipse' && obj.ellipse) {
            const el = obj.ellipse;
            const cx = +el.cx, cy = +el.cy, rx = Math.max(1, +el.rx), ry = Math.max(1, +el.ry);
            handles.push(
                { key: 'left', x: cx - rx, y: cy, cursor: 'ew-resize' },
                { key: 'right', x: cx + rx, y: cy, cursor: 'ew-resize' },
                { key: 'top', x: cx, y: cy - ry, cursor: 'ns-resize' },
                { key: 'bottom', x: cx, y: cy + ry, cursor: 'ns-resize' },
                { key: 'tl', x: cx - rx, y: cy - ry, cursor: 'nwse-resize' },
                { key: 'tr', x: cx + rx, y: cy - ry, cursor: 'nesw-resize' },
                { key: 'br', x: cx + rx, y: cy + ry, cursor: 'nwse-resize' },
                { key: 'bl', x: cx - rx, y: cy + ry, cursor: 'nesw-resize' }
            );
        } else if (obj.type === 'cuboid' && Array.isArray(obj.points) && obj.points.length >= 8) {
            obj.points.forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'crosshair' });
            });
        } else if (obj.type === 'obb' && Array.isArray(obj.points)) {
            obj.points.forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'nwse-resize' });
            });
        }
        return handles;
    }

    getHandleAt(pt, obj) {
        if (!obj) return null;
        const handles = this.getObjectHandles(obj);
        const radius = this.px(10.0);
        for (const h of handles) {
            if (Math.hypot(pt.x - h.x, pt.y - h.y) <= radius) {
                return h;
            }
        }
        return null;
    }

    onMouseDown(pt, e) {
        if (e.button === 1 || this.core.isSpacePressed) return;
        if (e.detail === 2) { this.finishCurrent(true); return; }
        this.hoverPoint = pt;

        // 1. Check if clicking on any handle of the currently selected object
        const selObj = this.core.getSelectedObject();
        if (selObj) {
            const h = this.getHandleAt(pt, selObj);
            if (h) {
                this.drag = {
                    mode: 'resize',
                    id: selObj.id,
                    handle: h,
                    snapshot: JSON.parse(JSON.stringify(selObj)),
                    start: { x: pt.x, y: pt.y },
                    moved: false
                };
                this.core.render();
                return;
            }
        }

        // 2. Check if clicking on any handle of other objects
        const objects = this.core.getSortedObjects().slice().reverse();
        for (const obj of objects) {
            const h = this.getHandleAt(pt, obj);
            if (h) {
                this.core.selectedObjectId = obj.id;
                this.drag = {
                    mode: 'resize',
                    id: obj.id,
                    handle: h,
                    snapshot: JSON.parse(JSON.stringify(obj)),
                    start: { x: pt.x, y: pt.y },
                    moved: false
                };
                this.core.updateSidebarList();
                this.core.render();
                return;
            }
        }

        // 3. Selection tool
        if (this.tool === 'select') {
            const hit = this.hitTest(pt);
            this.core.selectedObjectId = hit ? hit.id : null;
            this.core.updateSidebarList();
            if (hit) {
                const snapshot = JSON.parse(JSON.stringify(hit));
                this.drag = {
                    mode: 'move',
                    id: hit.id,
                    start: { x: pt.x, y: pt.y },
                    snapshot: snapshot,
                    moved: false
                };
            }
            this.core.render();
            return;
        }

        const cls = this.requireClass();
        if (!cls) return;

        if (this.tool === 'polygon') {
            if (this.polygonPoints.length >= 3) {
                const first = this.polygonPoints[0];
                if (Math.hypot(pt.x - first[0], pt.y - first[1]) <= this.px(12)) { this.finishCurrent(true); return; }
            }
            this.polygonPoints.push([pt.x, pt.y]);
            this.core.render();
            return;
        }
        if (this.tool === 'polyline') {
            if (this.polylinePoints.length >= 2) {
                const first = this.polylinePoints[0];
                if (Math.hypot(pt.x - first[0], pt.y - first[1]) <= this.px(10)) { this.finishCurrent(true); return; }
            }
            this.polylinePoints.push([pt.x, pt.y]);
            this.core.render();
            return;
        }
        if (this.tool === 'points') {
            this.pointsBuffer.push([pt.x, pt.y]);
            this.core.render();
            return;
        }
        // Drag tools
        this.startPoint = { x: pt.x, y: pt.y };
        if (this.tool === 'bbox') {
            this.previewBox = [pt.x, pt.y, pt.x, pt.y];
        } else if (this.tool === 'ellipse') {
            this.previewEllipse = { cx: pt.x, cy: pt.y, rx: 0, ry: 0 };
        } else if (this.tool === 'cuboid') {
            this.previewCuboid = this.makeCuboid(pt.x, pt.y, pt.x, pt.y);
        }
        this.core.render();
    }

    makeCuboid(x1, y1, x2, y2) {
        const left = Math.min(x1, x2), right = Math.max(x1, x2);
        const top = Math.min(y1, y2), bottom = Math.max(y1, y2);
        const w = right - left, h = bottom - top;
        const dx = Math.max(4, w * 0.28), dy = Math.max(4, h * 0.28);
        return [
            [left, top], [right, top], [right, bottom], [left, bottom],
            [left + dx, top - dy], [right + dx, top - dy],
            [right + dx, bottom - dy], [left + dx, bottom - dy]
        ];
    }

    onMouseMove(pt, e) {
        this.hoverPoint = pt;
        if (this.drag) {
            const dx = pt.x - this.drag.start.x;
            const dy = pt.y - this.drag.start.y;
            if (Math.hypot(dx, dy) > 0.5) this.drag.moved = true;
            const obj = this.core.annotations.objects.find(o => o.id === this.drag.id);
            if (obj) {
                if (this.drag.mode === 'resize') {
                    this.resizeObject(obj, this.drag.snapshot, this.drag.handle, pt);
                } else {
                    this.translateObject(obj, this.drag.snapshot, dx, dy);
                }
                this.core.render();
                return;
            }
        }

        // Hover cursor hints for handles or object bodies
        if (!this.startPoint && !this.polygonPoints.length && !this.polylinePoints.length && !this.pointsBuffer.length && this.core && this.core.canvas) {
            const selObj = this.core.getSelectedObject();
            let hoverHandle = selObj ? this.getHandleAt(pt, selObj) : null;
            if (!hoverHandle) {
                const objects = this.core.getSortedObjects ? this.core.getSortedObjects().slice().reverse() : (this.core.annotations.objects || []);
                for (const o of objects) {
                    hoverHandle = this.getHandleAt(pt, o);
                    if (hoverHandle) break;
                }
            }
            if (hoverHandle && hoverHandle.cursor) {
                this.core.canvas.style.cursor = hoverHandle.cursor;
            } else if (this.tool === 'select') {
                const hit = this.hitTest(pt);
                this.core.canvas.style.cursor = hit ? 'move' : 'default';
            } else {
                this.core.canvas.style.cursor = 'crosshair';
            }
        }

        if (!this.startPoint) {
            if (this.polygonPoints.length || this.polylinePoints.length || this.pointsBuffer.length) this.core.render();
            return;
        }
        if (this.tool === 'bbox') {
            this.previewBox = [
                Math.min(this.startPoint.x, pt.x), Math.min(this.startPoint.y, pt.y),
                Math.max(this.startPoint.x, pt.x), Math.max(this.startPoint.y, pt.y)
            ];
        } else if (this.tool === 'ellipse') {
            const cx = (this.startPoint.x + pt.x) / 2, cy = (this.startPoint.y + pt.y) / 2;
            this.previewEllipse = { cx: cx, cy: cy, rx: Math.abs(pt.x - this.startPoint.x) / 2, ry: Math.abs(pt.y - this.startPoint.y) / 2, rotation: 0 };
        } else if (this.tool === 'cuboid') {
            this.previewCuboid = this.makeCuboid(this.startPoint.x, this.startPoint.y, pt.x, pt.y);
        }
        this.core.render();
    }

    onMouseUp(pt, e) {
        if (this.drag) {
            if (this.drag.moved) {
                this.core.saveAnnotations();
                if (typeof this.core.onAnnotationsChanged === 'function') {
                    this.core.onAnnotationsChanged(this.core.annotations);
                }
            }
            this.drag = null;
            this.core.updateSidebarList();
            this.core.render();
            return;
        }
        if (!this.startPoint) return;
        const cls = this.getSelectedClass();
        if (!cls) { this.cancelCurrent(); return; }
        if (this.tool === 'bbox' && this.previewBox) {
            const [x1, y1, x2, y2] = this.previewBox;
            if (x2 - x1 > 3 && y2 - y1 > 3) this.commit(this.newObject('bbox', cls, { bbox: [x1, y1, x2, y2] }));
        } else if (this.tool === 'ellipse' && this.previewEllipse) {
            const el = this.previewEllipse;
            if (el.rx > 2 && el.ry > 2) {
                this.commit(this.newObject('ellipse', cls, {
                    ellipse: { cx: el.cx, cy: el.cy, rx: el.rx, ry: el.ry, rotation: 0 },
                    points: [[el.cx, el.cy]], rotation: 0
                }));
            }
        } else if (this.tool === 'cuboid' && this.previewCuboid) {
            const pts = this.previewCuboid;
            const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
            this.commit(this.newObject('cuboid', cls, {
                points: pts,
                cuboid: {
                    points: pts,
                    center: [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2, 0],
                    dimensions: [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1],
                    coordinate_system: 'image'
                }
            }));
        }
        this.startPoint = null;
        this.previewBox = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.core.render();
    }

    onContextMenu(pt, e) {
        if (this.polygonPoints.length || this.polylinePoints.length || this.pointsBuffer.length) {
            this.finishCurrent(true);
        }
    }

    resizeObject(obj, snapshot, handle, pt) {
        if (!obj || !snapshot || !handle) return;
        const key = handle.key;

        if (obj.type === 'bbox' && snapshot.bbox) {
            const [sx1, sy1, sx2, sy2] = snapshot.bbox;
            const minX = Math.min(sx1, sx2), maxX = Math.max(sx1, sx2);
            const minY = Math.min(sy1, sy2), maxY = Math.max(sy1, sy2);

            let x1 = minX, y1 = minY, x2 = maxX, y2 = maxY;
            if (key === 'tl') { x1 = pt.x; y1 = pt.y; }
            else if (key === 'tr') { x2 = pt.x; y1 = pt.y; }
            else if (key === 'br') { x2 = pt.x; y2 = pt.y; }
            else if (key === 'bl') { x1 = pt.x; y2 = pt.y; }
            else if (key === 'tm') { y1 = pt.y; }
            else if (key === 'bm') { y2 = pt.y; }
            else if (key === 'lm') { x1 = pt.x; }
            else if (key === 'rm') { x2 = pt.x; }

            obj.bbox = [
                Math.round(Math.min(x1, x2)),
                Math.round(Math.min(y1, y2)),
                Math.round(Math.max(x1, x2)),
                Math.round(Math.max(y1, y2))
            ];
        } else if ((obj.type === 'polygon' || obj.type === 'polyline') && Array.isArray(obj.points)) {
            const idx = handle.index;
            if (idx !== undefined && idx >= 0 && idx < obj.points.length) {
                obj.points[idx] = [Math.round(pt.x), Math.round(pt.y)];
                if (obj.polygon && obj.polygon.length === obj.points.length) {
                    obj.polygon[idx] = [Math.round(pt.x), Math.round(pt.y)];
                }
            }
        } else if (obj.type === 'points' && Array.isArray(obj.points)) {
            const idx = handle.index;
            if (idx !== undefined && idx >= 0 && idx < obj.points.length) {
                obj.points[idx] = [Math.round(pt.x), Math.round(pt.y)];
            }
        } else if (obj.type === 'ellipse' && snapshot.ellipse) {
            const el = snapshot.ellipse;
            const cx = +el.cx, cy = +el.cy;
            let rx = +el.rx, ry = +el.ry;
            if (key === 'left' || key === 'right') {
                rx = Math.max(2, Math.abs(pt.x - cx));
            } else if (key === 'top' || key === 'bottom') {
                ry = Math.max(2, Math.abs(pt.y - cy));
            } else if (key === 'tl' || key === 'tr' || key === 'br' || key === 'bl') {
                rx = Math.max(2, Math.abs(pt.x - cx));
                ry = Math.max(2, Math.abs(pt.y - cy));
            }
            obj.ellipse = Object.assign({}, el, { rx: Math.round(rx), ry: Math.round(ry) });
            obj.points = [[cx, cy]];
        } else if (obj.type === 'cuboid' && Array.isArray(snapshot.points) && snapshot.points.length >= 8) {
            const idx = handle.index;
            if (idx !== undefined && idx >= 0 && idx < 8) {
                if (idx < 4) {
                    const front = snapshot.points.slice(0, 4);
                    let minX = Math.min(front[0][0], front[3][0]);
                    let maxX = Math.max(front[1][0], front[2][0]);
                    let minY = Math.min(front[0][1], front[1][1]);
                    let maxY = Math.max(front[2][1], front[3][1]);

                    if (idx === 0) { minX = pt.x; minY = pt.y; }
                    else if (idx === 1) { maxX = pt.x; minY = pt.y; }
                    else if (idx === 2) { maxX = pt.x; maxY = pt.y; }
                    else if (idx === 3) { minX = pt.x; maxY = pt.y; }

                    const left = Math.round(Math.min(minX, maxX));
                    const right = Math.round(Math.max(minX, maxX));
                    const top = Math.round(Math.min(minY, maxY));
                    const bottom = Math.round(Math.max(minY, maxY));
                    const dx = snapshot.points[4][0] - snapshot.points[0][0];
                    const dy = snapshot.points[0][1] - snapshot.points[4][1];

                    obj.points = [
                        [left, top], [right, top], [right, bottom], [left, bottom],
                        [left + dx, top - dy], [right + dx, top - dy],
                        [right + dx, bottom - dy], [left + dx, bottom - dy]
                    ];
                } else {
                    const fi = idx - 4;
                    const newDx = pt.x - snapshot.points[fi][0];
                    const newDy = snapshot.points[fi][1] - pt.y;
                    obj.points = snapshot.points.map((p, k) => {
                        if (k < 4) return [p[0], p[1]];
                        return [Math.round(snapshot.points[k - 4][0] + newDx), Math.round(snapshot.points[k - 4][1] - newDy)];
                    });
                }
                const xs = obj.points.map(p => p[0]), ys = obj.points.map(p => p[1]);
                if (!obj.cuboid) obj.cuboid = {};
                obj.cuboid.points = obj.points;
                obj.cuboid.center = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2, 0];
                obj.cuboid.dimensions = [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1];
            }
        } else if (obj.type === 'obb' && Array.isArray(snapshot.points) && snapshot.points.length >= 4) {
            const idx = handle.index;
            if (idx !== undefined && idx >= 0 && idx < obj.points.length) {
                obj.points[idx] = [Math.round(pt.x), Math.round(pt.y)];
                if (obj.obb) obj.obb.corners = obj.points;
            }
        }
    }

    translateObject(obj, snapshot, dx, dy) {
        const move = p => [Math.round(p[0] + dx), Math.round(p[1] + dy)];
        if (obj.type === 'bbox' && snapshot.bbox) {
            obj.bbox = [
                Math.round(snapshot.bbox[0] + dx),
                Math.round(snapshot.bbox[1] + dy),
                Math.round(snapshot.bbox[2] + dx),
                Math.round(snapshot.bbox[3] + dy)
            ];
        } else if (obj.type === 'ellipse' && snapshot.ellipse) {
            obj.ellipse = Object.assign({}, snapshot.ellipse, {
                cx: Math.round(snapshot.ellipse.cx + dx),
                cy: Math.round(snapshot.ellipse.cy + dy)
            });
            if (snapshot.points) obj.points = snapshot.points.map(move);
        } else if (obj.type === 'cuboid' && snapshot.points) {
            obj.points = snapshot.points.map(move);
            if (snapshot.cuboid) {
                obj.cuboid = JSON.parse(JSON.stringify(snapshot.cuboid));
                if (Array.isArray(obj.cuboid.points)) obj.cuboid.points = obj.cuboid.points.map(move);
                if (Array.isArray(obj.cuboid.center)) obj.cuboid.center = [Math.round(obj.cuboid.center[0] + dx), Math.round(obj.cuboid.center[1] + dy), obj.cuboid.center[2] || 0];
            }
        } else if (snapshot.points) {
            obj.points = snapshot.points.map(move);
            if (obj.polygon) obj.polygon = obj.points;
        } else if (snapshot.keypoints) {
            obj.keypoints = snapshot.keypoints.map(k => Object.assign({}, k, { x: Math.round(k.x + dx), y: Math.round(k.y + dy) }));
        }
    }

    drawLabel(ctx, text, x, y, selected, classColor) {
        const fontSize = Math.max(10, Math.round(this.px(11)));
        const padX = Math.round(this.px(5));
        const tagH = Math.round(fontSize * 1.55);
        ctx.font = `bold ${fontSize}px "JetBrains Mono", monospace`;
        const width = ctx.measureText(text).width + padX * 2;
        ctx.fillStyle = selected ? '#ffffff' : (classColor || '#38BDF8');
        ctx.fillRect(x, Math.max(0, y - tagH), width, tagH);
        ctx.fillStyle = '#09090b';
        ctx.fillText(text, x + padX, Math.max(fontSize, y - Math.round(fontSize * 0.3)));
    }

    render(ctx, annotations, selectedId) {
        const objects = (annotations.objects || []).slice().sort((a, b) => (a.z_order || 0) - (b.z_order || 0));
        for (const obj of objects) {
            const selected = obj.id === selectedId;
            const classColor = this.core.classColorFor(obj.label);
            const color = selected ? '#ffffff' : classColor;
            const baseLw = (this.core && this.core.lineWidth) ? this.core.lineWidth : 2;
            const lw = this.px(selected ? baseLw + 1 : baseLw);
            const fillAlpha = selected ? this.core.fillAlphaForState('selected', 0.55) : this.core.fillAlphaForState('default');
            ctx.save();
            ctx.strokeStyle = color;
            ctx.lineWidth = lw;
            ctx.setLineDash((this.drag && this.drag.id === obj.id && this.drag.moved) ? [this.px(4), this.px(3)] : (obj.occluded ? [this.px(6), this.px(4)] : []));
            let labelAt = null;
            if (obj.type === 'bbox' && obj.bbox) {
                const [x1, y1, x2, y2] = obj.bbox;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                ctx.fillStyle = this.core.colorWithAlpha(classColor, selected ? this.core.fillAlphaForState('selected', 0.55) : this.core.fillAlphaForState('default', 0.25));
                ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
                labelAt = [Math.min(x1, x2), Math.min(y1, y2)];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'polygon' && obj.points && obj.points.length >= 3) {
                ctx.beginPath();
                ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                ctx.closePath();
                ctx.fillStyle = this.core.colorWithAlpha(classColor, selected ? Math.min(0.55, this.core.maskOpacity) : this.core.fillAlphaForState('default'));
                ctx.fill();
                ctx.stroke();
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'polyline' && obj.points && obj.points.length >= 2) {
                ctx.beginPath();
                ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                ctx.stroke();
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'points' && obj.points) {
                const r = this.px(selected ? 5 : 4);
                for (const p of obj.points) {
                    ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
                    ctx.beginPath(); ctx.arc(p[0], p[1], r + this.px(1.5), 0, Math.PI * 2); ctx.stroke();
                }
                labelAt = [obj.points[0][0], obj.points[0][1] - this.px(6)];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'ellipse' && obj.ellipse) {
                const el = obj.ellipse;
                ctx.beginPath();
                ctx.ellipse(+el.cx, +el.cy, Math.max(0.1, +el.rx), Math.max(0.1, +el.ry), (+(el.rotation || 0)) * Math.PI / 180, 0, Math.PI * 2);
                ctx.fillStyle = this.core.colorWithAlpha(classColor, selected ? this.core.fillAlphaForState('selected', 0.6) : this.core.fillAlphaForState('default', 0.35));
                ctx.fill();
                ctx.stroke();
                labelAt = [+el.cx - +el.rx, +el.cy - +el.ry];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'cuboid' && obj.points && obj.points.length >= 8) {
                const p = obj.points;
                const edges = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
                ctx.beginPath();
                ctx.moveTo(p[0][0], p[0][1]);
                [1, 2, 3].forEach(i => ctx.lineTo(p[i][0], p[i][1]));
                ctx.closePath();
                ctx.fillStyle = selected ? 'rgba(255,255,255,0.14)' : this.core.colorWithAlpha(classColor, 0.10);
                ctx.fill();
                ctx.beginPath();
                edges.forEach(([a, b]) => { ctx.moveTo(p[a][0], p[a][1]); ctx.lineTo(p[b][0], p[b][1]); });
                ctx.stroke();
                labelAt = [p[0][0], p[0][1] - this.px(6)];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'cuboid' && obj.bbox) {
                const [x1, y1, x2, y2] = obj.bbox;
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                labelAt = [x1, y1];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'obb' && obj.points && obj.points.length >= 4) {
                ctx.beginPath();
                ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                ctx.closePath(); ctx.stroke();
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj));
            } else if (obj.type === 'keypoint' && obj.keypoints) {
                obj.keypoints.forEach(k => {
                    if ((k.v === undefined ? 2 : k.v) > 0) {
                        ctx.beginPath(); ctx.arc(k.x, k.y, this.px(4), 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
                    }
                });
                labelAt = [obj.keypoints[0].x, obj.keypoints[0].y];
            }
            ctx.setLineDash([]);
            if (labelAt) {
                let text = obj.label || 'object';
                if (obj.type === 'points') text += ` (${(obj.points || []).length})`;
                if (obj.occluded) text += ' [OCC]';
                if (obj.attributes && Object.keys(obj.attributes).length) text += ' •';
                if (this.core.labelVisible(false, selected)) this.drawLabel(ctx, text, labelAt[0], labelAt[1], selected, classColor);
            }
            ctx.restore();
        }

        // Pending shapes
        ctx.save();
        ctx.strokeStyle = '#38bdf8';
        ctx.fillStyle = 'rgba(56,189,248,0.14)';
        ctx.lineWidth = this.px(2);
        ctx.setLineDash([this.px(5), this.px(4)]);
        if (this.previewBox) {
            const [x1, y1, x2, y2] = this.previewBox;
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        }
        if (this.previewEllipse) {
            const el = this.previewEllipse;
            ctx.beginPath();
            ctx.ellipse(el.cx, el.cy, Math.max(0.1, el.rx), Math.max(0.1, el.ry), 0, 0, Math.PI * 2);
            ctx.stroke();
        }
        if (this.previewCuboid) {
            const p = this.previewCuboid;
            [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([a, b]) => {
                ctx.beginPath(); ctx.moveTo(p[a][0], p[a][1]); ctx.lineTo(p[b][0], p[b][1]); ctx.stroke();
            });
        }
        const finishStroke = (points, closed) => {
            if (!points.length) return;
            ctx.beginPath();
            ctx.moveTo(points[0][0], points[0][1]);
            for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
            if (closed && points.length >= 3) ctx.closePath();
            if (this.hoverPoint) ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y);
            ctx.stroke();
            points.forEach(p => { ctx.fillStyle = '#38bdf8'; ctx.fillRect(p[0] - this.px(2), p[1] - this.px(2), this.px(4), this.px(4)); });
        };
        finishStroke(this.polygonPoints, true);
        finishStroke(this.polylinePoints, false);
        this.pointsBuffer.forEach(p => {
            ctx.beginPath(); ctx.arc(p[0], p[1], this.px(4), 0, Math.PI * 2); ctx.fill();
        });
        ctx.restore();
    }

    drawHandles(ctx, handles) {
        if (!handles || !handles.length) return;
        const r = this.px(((this.core && this.core.pointRadius) ? this.core.pointRadius : 4));
        ctx.save();
        handles.forEach(h => {
            const x = (typeof h.x === 'number') ? h.x : (Array.isArray(h) ? h[0] : 0);
            const y = (typeof h.y === 'number') ? h.y : (Array.isArray(h) ? h[1] : 0);
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(x - r, y - r, r * 2, r * 2);
            ctx.strokeStyle = '#09090b';
            ctx.lineWidth = Math.max(1, this.px(1.5));
            ctx.strokeRect(x - r, y - r, r * 2, r * 2);
        });
        ctx.restore();
    }
}

$(document).on('click', '.shape-tool-btn', function (e) {
    e.preventDefault();
    const tool = $(this).data('tool');
    if (window.annotationCore && window.annotationCore.annotator && window.annotationCore.annotator.setTool) {
        window.annotationCore.annotator.setTool(tool);
    }
});
$(document).on('click', '#btn-shape-finish', function (e) {
    e.preventDefault();
    if (window.annotationCore && window.annotationCore.annotator && window.annotationCore.annotator.finishCurrent) {
        window.annotationCore.annotator.finishCurrent(true);
    }
});
$(document).on('click', '#btn-shape-cancel', function (e) {
    e.preventDefault();
    if (window.annotationCore && window.annotationCore.annotator && window.annotationCore.annotator.cancelCurrent) {
        window.annotationCore.annotator.cancelCurrent();
    }
});
