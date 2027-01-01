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
        this.hoveredObjectId = null;
        this.hoveredHandle = null; // { id, key, index }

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
        this.drag = null;
        this.hoveredObjectId = null;
        this.hoveredHandle = null;
        this.hoverPoint = null;
        if (this.core) this.core.render();
    }

    polygonRing(obj) {
        if (!obj) return null;
        if (Array.isArray(obj.points) && obj.points.length >= 3) return obj.points;
        if (Array.isArray(obj.polygon) && obj.polygon.length >= 3) return obj.polygon;
        return null;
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
        const ring = (obj.type === 'polygon') ? this.polygonRing(obj) : null;
        const pts = ring || ((obj.points && obj.points.length) ? obj.points : null);
        if (pts && pts.length) {
            const xs = pts.map(p => +p[0]), ys = pts.map(p => +p[1]);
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
            if (obj.type === 'polygon') {
                const ring = this.polygonRing(obj);
                if (!ring) continue;
                if (!this.pointInPolygon(pt, ring)) continue;
                const inHole = (obj.holes || []).some(hole =>
                    hole && hole.length >= 3 && this.pointInPolygon(pt, hole));
                if (!inHole) return obj;
            } else if (obj.type === 'polyline' && obj.points && obj.points.length >= 2) {
                if (this.distanceToPolyline(pt, obj.points) <= this.px(7)) return obj;
            } else if (obj.type === 'points' && obj.points && obj.points.length) {
                for (const p of obj.points) {
                    if (Math.hypot(pt.x - p[0], pt.y - p[1]) <= this.px(10)) return obj;
                }
            } else if (obj.type === 'ellipse' && obj.ellipse) {
                const el = obj.ellipse;
                const rx = Math.max(0.1, +el.rx) + pad, ry = Math.max(0.1, +el.ry) + pad;
                const t = (+(el.rotation || 0)) * Math.PI / 180;
                const dx = pt.x - (+el.cx), dy = pt.y - (+el.cy);
                const lx = dx * Math.cos(t) + dy * Math.sin(t);
                const ly = -dx * Math.sin(t) + dy * Math.cos(t);
                if ((lx * lx) / (rx * rx) + (ly * ly) / (ry * ry) <= 1) return obj;
            } else if (obj.type === 'cuboid' && obj.points && obj.points.length >= 8) {
                if (this.pointInPolygon(pt, obj.points.slice(0, 4)) ||
                    this.pointInPolygon(pt, obj.points.slice(4, 8))) return obj;
            } else if (obj.type === 'obb' && obj.points && obj.points.length >= 4) {
                if (this.pointInPolygon(pt, obj.points)) return obj;
            } else if (obj.type === 'keypoint' && obj.keypoints && obj.keypoints.length) {
                for (const k of obj.keypoints) {
                    if (Math.hypot(pt.x - k.x, pt.y - k.y) <= this.px(10)) return obj;
                }
            } else if (obj.type === 'bbox' || obj.type === 'cuboid') {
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
            if (maxX - minX >= this.px(20) && maxY - minY >= this.px(20)) {
                handles.push(
                    { key: 'tm', x: midX, y: minY, cursor: 'ns-resize' },
                    { key: 'bm', x: midX, y: maxY, cursor: 'ns-resize' },
                    { key: 'lm', x: minX, y: midY, cursor: 'ew-resize' },
                    { key: 'rm', x: maxX, y: midY, cursor: 'ew-resize' }
                );
            }
        } else if (obj.type === 'polygon' && this.polygonRing(obj)) {
            this.polygonRing(obj).forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'crosshair' });
            });
            (obj.holes || []).forEach((hole, h) => {
                if (!hole || hole.length < 3) return;
                hole.forEach((p, i) => {
                    handles.push({
                        key: `hole_${h}_${i}`, holeIndex: h, index: i,
                        x: p[0], y: p[1], cursor: 'crosshair'
                    });
                });
            });
        } else if (obj.type === 'polyline' && Array.isArray(obj.points)) {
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
                    if (this.core.canvas && this.drag.handle && this.drag.handle.cursor) {
                        this.core.canvas.style.cursor = this.drag.handle.cursor;
                    }
                } else {
                    this.translateObject(obj, this.drag.snapshot, dx, dy);
                    if (this.core.canvas) this.core.canvas.style.cursor = 'grabbing';
                }
                this.core.render();
                return;
            }
        }

        const drawing = Boolean(this.startPoint || this.polygonPoints.length ||
            this.polylinePoints.length || this.pointsBuffer.length);
        if (!drawing) {
            // Hover object + handle tracking; render only on change.
            const prevObjectId = this.hoveredObjectId;
            const prevHandle = this.hoveredHandle;
            const hit = this.hitTest(pt);
            this.hoveredObjectId = hit ? hit.id : null;
            let hoverHandle = null;
            let hoverHandleOwner = null;
            const selObj = this.core.getSelectedObject();
            if (selObj) {
                hoverHandle = this.getHandleAt(pt, selObj);
                if (hoverHandle) hoverHandleOwner = selObj;
            }
            if (!hoverHandle) {
                const objects = this.core.getSortedObjects().slice().reverse();
                for (const o of objects) {
                    hoverHandle = this.getHandleAt(pt, o);
                    if (hoverHandle) { hoverHandleOwner = o; break; }
                }
            }
            this.hoveredHandle = hoverHandle
                ? { id: hoverHandleOwner.id, key: hoverHandle.key, index: hoverHandle.index }
                : null;
            if (this.core.canvas) {
                if (hoverHandle && hoverHandle.cursor) {
                    this.core.canvas.style.cursor = hoverHandle.cursor;
                } else if (this.tool === 'select') {
                    this.core.canvas.style.cursor = hit ? 'move' : 'default';
                } else {
                    this.core.canvas.style.cursor = 'crosshair';
                }
            }
            if (prevObjectId !== this.hoveredObjectId ||
                JSON.stringify(prevHandle) !== JSON.stringify(this.hoveredHandle)) {
                this.core.render();
            }
            return;
        }

        this.hoveredObjectId = null;
        this.hoveredHandle = null;
        if (this.core.canvas) this.core.canvas.style.cursor = 'crosshair';
        if (!this.startPoint) {
            this.core.render();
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
            if (this.core.canvas) this.core.canvas.style.cursor = 'default';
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
            const frontW = Math.abs(pts[1][0] - pts[0][0]);
            const frontH = Math.abs(pts[3][1] - pts[0][1]);
            if (frontW > 3 && frontH > 3) {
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

            const MIN_SIZE = 4;
            if (key === 'tl' || key === 'bl' || key === 'lm') x1 = Math.min(x1, x2 - MIN_SIZE);
            if (key === 'tr' || key === 'br' || key === 'rm') x2 = Math.max(x2, x1 + MIN_SIZE);
            if (key === 'tl' || key === 'tr' || key === 'tm') y1 = Math.min(y1, y2 - MIN_SIZE);
            if (key === 'bl' || key === 'br' || key === 'bm') y2 = Math.max(y2, y1 + MIN_SIZE);
            obj.bbox = [
                Math.round(Math.min(x1, x2)),
                Math.round(Math.min(y1, y2)),
                Math.round(Math.max(x1, x2)),
                Math.round(Math.max(y1, y2))
            ];
        } else if (obj.type === 'polygon' && key.indexOf('hole_') === 0) {
            const hole = (obj.holes || [])[handle.holeIndex];
            if (hole && handle.index >= 0 && handle.index < hole.length) {
                hole[handle.index] = [Math.round(pt.x), Math.round(pt.y)];
            }
        } else if ((obj.type === 'polygon' || obj.type === 'polyline') &&
                   (Array.isArray(obj.points) || Array.isArray(obj.polygon))) {
            const idx = handle.index;
            const ring = Array.isArray(obj.points) ? obj.points : obj.polygon;
            if (idx !== undefined && idx >= 0 && idx < ring.length) {
                ring[idx] = [Math.round(pt.x), Math.round(pt.y)];
                if (Array.isArray(obj.points) && Array.isArray(obj.polygon) &&
                    obj.polygon.length === obj.points.length) {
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

                    if (idx === 0 || idx === 3) minX = Math.min(minX, maxX - 4);
                    if (idx === 1 || idx === 2) maxX = Math.max(maxX, minX + 4);
                    if (idx === 0 || idx === 1) minY = Math.min(minY, maxY - 4);
                    if (idx === 2 || idx === 3) maxY = Math.max(maxY, minY + 4);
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
        } else if (snapshot.points || snapshot.polygon) {
            if (snapshot.points) obj.points = snapshot.points.map(move);
            if (snapshot.polygon) obj.polygon = snapshot.polygon.map(move);
            if (Array.isArray(snapshot.holes)) {
                obj.holes = snapshot.holes.map(hole =>
                    (hole || []).map(move));
            }
            if (obj.type === 'obb' && obj.obb) obj.obb.corners = obj.points;
        } else if (snapshot.keypoints) {
            obj.keypoints = snapshot.keypoints.map(k => Object.assign({}, k, { x: Math.round(k.x + dx), y: Math.round(k.y + dy) }));
        }
    }

    drawLabel(ctx, text, x, y, selected, classColor, hovered) {
        const fontSize = Math.max(10, Math.round(this.px(11)));
        const padX = Math.round(this.px(5));
        const tagH = Math.round(fontSize * 1.55);
        ctx.font = `bold ${fontSize}px "JetBrains Mono", monospace`;
        const width = ctx.measureText(text).width + padX * 2;
        const top = Math.max(0, y - tagH);
        ctx.fillStyle = selected ? '#ffffff' : (classColor || '#38BDF8');
        ctx.fillRect(x, top, width, tagH);
        if (hovered && !selected) {
            ctx.strokeStyle = '#FFFFFF';
            ctx.lineWidth = this.px(1);
            ctx.strokeRect(x, top, width, tagH);
        }
        ctx.fillStyle = '#09090b';
        ctx.fillText(text, x + padX, Math.max(fontSize, y - Math.round(fontSize * 0.3)));
    }

    drawCapsule(ctx, text, x, y) {
        ctx.save();
        const fontSize = Math.max(10, Math.round(this.px(11)));
        ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
        const padX = this.px(5), padY = this.px(2);
        const w = ctx.measureText(text).width + padX * 2;
        const h = fontSize + padY * 2;
        ctx.fillStyle = 'rgba(9, 9, 11, 0.85)';
        ctx.fillRect(x, y, w, h);
        ctx.fillStyle = '#F1F5F9';
        ctx.fillText(text, x + padX, y + h - padY - this.px(2));
        ctx.restore();
    }

    render(ctx, annotations, selectedId) {
        const objects = (annotations.objects || []).slice().sort((a, b) => (a.z_order || 0) - (b.z_order || 0));
        for (const obj of objects) {
            const selected = obj.id === selectedId;
            const hovered = obj.id === this.hoveredObjectId;
            const dragging = Boolean(this.drag && this.drag.id === obj.id && this.drag.moved);
            const classColor = this.core.classColorFor(obj.label);
            const baseLw = (this.core && this.core.lineWidth) ? this.core.lineWidth : 2;
            const state = dragging ? 'dragging' : (selected ? 'selected' : (hovered ? 'hover' : 'default'));
            ctx.save();
            ctx.setLineDash(dragging ? [this.px(4), this.px(3)] : (obj.occluded ? [this.px(6), this.px(4)] : []));
            let labelAt = null;
            let capsuleText = null;
            const strokeFor = (extra) => {
                ctx.strokeStyle = selected ? '#ffffff' : classColor;
                ctx.lineWidth = this.px(baseLw + extra);
            };
            const hoverExtra = (selected || dragging) ? 1 : (hovered ? 0.5 : 0);

            if (obj.type === 'bbox' && obj.bbox) {
                const [x1, y1, x2, y2] = obj.bbox;
                const factor = { default: 0.25, hover: 0.45, selected: 0.55, dragging: 0.65 }[state];
                ctx.fillStyle = this.core.colorWithAlpha(classColor, this.core.fillAlphaForState(state, factor));
                ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
                if (state === 'default') {
                    ctx.strokeStyle = 'rgba(9, 9, 11, 0.7)';
                    ctx.lineWidth = this.px(baseLw) + this.px(2);
                    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                }
                strokeFor(hoverExtra);
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                if (selected) {
                    ctx.save();
                    ctx.setLineDash([]);
                    ctx.strokeStyle = classColor;
                    ctx.lineWidth = this.px(1);
                    const inset = this.px(2);
                    ctx.strokeRect(Math.min(x1, x2) + inset, Math.min(y1, y2) + inset,
                        Math.abs(x2 - x1) - inset * 2, Math.abs(y2 - y1) - inset * 2);
                    ctx.restore();
                }
                labelAt = [Math.min(x1, x2), Math.min(y1, y2)];
                if (dragging) capsuleText = `${Math.round(Math.abs(x2 - x1))}\u00d7${Math.round(Math.abs(y2 - y1))} px`;
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'polygon' && this.polygonRing(obj)) {
                const ring = this.polygonRing(obj);
                ctx.beginPath();
                ctx.moveTo(ring[0][0], ring[0][1]);
                for (let i = 1; i < ring.length; i++) ctx.lineTo(ring[i][0], ring[i][1]);
                ctx.closePath();
                (obj.holes || []).forEach(hole => {
                    if (!hole || hole.length < 3) return;
                    ctx.moveTo(hole[0][0], hole[0][1]);
                    for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                    ctx.closePath();
                });
                const alpha = (this.core.maskOpacity !== undefined && this.core.maskOpacity !== null)
                    ? this.core.maskOpacity : 0.35;
                const fillAlpha = state === 'dragging' ? Math.min(0.60, alpha + 0.05)
                    : state === 'selected' ? Math.min(0.55, alpha)
                    : this.core.fillAlphaForState(state, state === 'hover' ? 0.65 : 0.45);
                ctx.fillStyle = this.core.colorWithAlpha(classColor, fillAlpha);
                ctx.fill('evenodd');
                strokeFor(hoverExtra);
                ctx.beginPath();
                ctx.moveTo(ring[0][0], ring[0][1]);
                for (let i = 1; i < ring.length; i++) ctx.lineTo(ring[i][0], ring[i][1]);
                ctx.closePath();
                ctx.stroke();
                (obj.holes || []).forEach(hole => {
                    if (!hole || hole.length < 3) return;
                    ctx.save();
                    ctx.strokeStyle = '#F87171';
                    ctx.lineWidth = this.px(selected ? 2 : 1.5);
                    ctx.setLineDash([this.px(4), this.px(3)]);
                    ctx.beginPath();
                    ctx.moveTo(hole[0][0], hole[0][1]);
                    for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                    ctx.closePath();
                    ctx.stroke();
                    ctx.restore();
                });
                labelAt = [ring[0][0], ring[0][1]];
                if (dragging) {
                    const bb = this.objectBBox(obj);
                    if (bb) capsuleText = `${Math.round(bb[2] - bb[0])}\u00d7${Math.round(bb[3] - bb[1])} px`;
                }
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'polyline' && obj.points && obj.points.length >= 2) {
                ctx.lineJoin = 'round';
                ctx.lineCap = 'round';
                strokeFor((selected || dragging) ? 1 : (hovered ? 1 : 0));
                ctx.beginPath();
                ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                ctx.stroke();
                if (selected) {
                    ctx.save();
                    ctx.setLineDash([]);
                    ctx.strokeStyle = classColor;
                    ctx.lineWidth = this.px(1);
                    ctx.beginPath();
                    ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                    for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                    ctx.stroke();
                    ctx.restore();
                }
                if (hovered && !selected) {
                    ctx.fillStyle = classColor;
                    obj.points.forEach(p => {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(4), 0, Math.PI * 2); ctx.fill();
                    });
                } else if (!selected) {
                    ctx.fillStyle = classColor;
                    [obj.points[0], obj.points[obj.points.length - 1]].forEach(p => {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(3), 0, Math.PI * 2); ctx.fill();
                    });
                }
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'points' && obj.points && obj.points.length) {
                obj.points.forEach((p, idx) => {
                    const isDragPoint = dragging && this.drag.handle && this.drag.handle.index === idx;
                    ctx.save();
                    ctx.setLineDash([]);
                    if (isDragPoint) {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(6), 0, Math.PI * 2);
                        ctx.fillStyle = '#38BDF8'; ctx.fill();
                        ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = this.px(2); ctx.stroke();
                    } else if (selected) {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(5), 0, Math.PI * 2);
                        ctx.fillStyle = '#FFFFFF'; ctx.fill();
                        ctx.strokeStyle = classColor; ctx.lineWidth = this.px(2); ctx.stroke();
                        const half = this.px(4);
                        ctx.fillStyle = '#FFFFFF';
                        ctx.fillRect(p[0] - half, p[1] - half, half * 2, half * 2);
                        ctx.strokeStyle = '#09090B'; ctx.lineWidth = this.px(1.5);
                        ctx.strokeRect(p[0] - half, p[1] - half, half * 2, half * 2);
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(2), 0, Math.PI * 2);
                        ctx.fillStyle = classColor; ctx.fill();
                    } else if (hovered) {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(5), 0, Math.PI * 2);
                        ctx.fillStyle = classColor; ctx.fill();
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(6.5), 0, Math.PI * 2);
                        ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = this.px(1.5); ctx.stroke();
                    } else {
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(4), 0, Math.PI * 2);
                        ctx.fillStyle = classColor; ctx.fill();
                        ctx.beginPath(); ctx.arc(p[0], p[1], this.px(5.5), 0, Math.PI * 2);
                        ctx.strokeStyle = '#09090B'; ctx.lineWidth = this.px(1.5); ctx.stroke();
                    }
                    ctx.restore();
                });
                labelAt = [obj.points[0][0], obj.points[0][1] - this.px(6)];
            } else if (obj.type === 'ellipse' && obj.ellipse) {
                const el = obj.ellipse;
                const factor = { default: 0.35, hover: 0.50, selected: 0.60, dragging: 0.65 }[state];
                ctx.beginPath();
                ctx.ellipse(+el.cx, +el.cy, Math.max(0.1, +el.rx), Math.max(0.1, +el.ry), (+(el.rotation || 0)) * Math.PI / 180, 0, Math.PI * 2);
                ctx.fillStyle = this.core.colorWithAlpha(classColor, this.core.fillAlphaForState(state, factor));
                ctx.fill();
                strokeFor(hoverExtra);
                ctx.stroke();
                if (selected) {
                    ctx.save();
                    ctx.setLineDash([]);
                    ctx.strokeStyle = '#38BDF8';
                    ctx.lineWidth = this.px(1.5);
                    const arm = this.px(3);
                    ctx.beginPath();
                    ctx.moveTo(+el.cx - arm, +el.cy); ctx.lineTo(+el.cx + arm, +el.cy);
                    ctx.moveTo(+el.cx, +el.cy - arm); ctx.lineTo(+el.cx, +el.cy + arm);
                    ctx.stroke();
                    ctx.restore();
                }
                labelAt = [+el.cx - +el.rx, +el.cy - +el.ry];
                if (dragging) capsuleText = `${Math.round(+el.rx)}\u00d7${Math.round(+el.ry)} px`;
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'cuboid' && obj.points && obj.points.length >= 8) {
                const p = obj.points;
                const frontFill = state === 'dragging' ? 'rgba(56, 189, 248, 0.18)'
                    : state === 'selected' ? 'rgba(255, 255, 255, 0.14)'
                    : this.core.colorWithAlpha(classColor, state === 'hover' ? 0.16 : 0.10);
                const traceFace = (indices) => {
                    ctx.beginPath();
                    ctx.moveTo(p[indices[0]][0], p[indices[0]][1]);
                    indices.slice(1).forEach(i => ctx.lineTo(p[i][0], p[i][1]));
                    ctx.closePath();
                };
                // Fill front, then back edges, depth edges, front edges.
                traceFace([0, 1, 2, 3]);
                ctx.fillStyle = frontFill;
                ctx.fill();
                const backAlpha = (state === 'hover') ? 0.90 : 0.75;
                ctx.save();
                ctx.strokeStyle = (selected || dragging) ? '#38BDF8'
                    : this.core.colorWithAlpha(classColor, backAlpha);
                ctx.lineWidth = this.px((selected || dragging) ? 2 : 1.5);
                ctx.setLineDash([this.px(4), this.px(3)]);
                traceFace([4, 5, 6, 7]);
                ctx.stroke();
                ctx.restore();
                ctx.save();
                ctx.strokeStyle = (selected || dragging) ? '#93C5FD'
                    : this.core.colorWithAlpha(classColor, backAlpha);
                ctx.lineWidth = this.px(1.5);
                ctx.setLineDash([]);
                ctx.beginPath();
                [[0, 4], [1, 5], [2, 6], [3, 7]].forEach(([a, b]) => {
                    ctx.moveTo(p[a][0], p[a][1]); ctx.lineTo(p[b][0], p[b][1]);
                });
                ctx.stroke();
                ctx.restore();
                strokeFor(hoverExtra);
                traceFace([0, 1, 2, 3]);
                ctx.stroke();
                labelAt = [p[0][0], p[0][1] - this.px(6)];
                if (dragging) {
                    capsuleText = `${Math.round(Math.abs(p[1][0] - p[0][0]))}\u00d7${Math.round(Math.abs(p[3][1] - p[0][1]))} px`;
                }
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'cuboid' && obj.bbox) {
                const [x1, y1, x2, y2] = obj.bbox;
                ctx.fillStyle = this.core.colorWithAlpha(classColor, 0.10);
                ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
                strokeFor(hoverExtra);
                ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                labelAt = [x1, y1];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'obb' && obj.points && obj.points.length >= 4) {
                ctx.beginPath();
                ctx.moveTo(obj.points[0][0], obj.points[0][1]);
                for (let i = 1; i < obj.points.length; i++) ctx.lineTo(obj.points[i][0], obj.points[i][1]);
                ctx.closePath();
                ctx.fillStyle = state === 'dragging' ? 'rgba(56, 189, 248, 0.28)'
                    : state === 'selected' ? 'rgba(56, 189, 248, 0.22)'
                    : this.core.colorWithAlpha(classColor,
                        this.core.fillAlphaForState(state, state === 'hover' ? 0.60 : 0.45));
                ctx.fill();
                ctx.strokeStyle = (selected || dragging) ? '#38BDF8' : classColor;
                ctx.lineWidth = this.px(baseLw + hoverExtra);
                ctx.stroke();
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'keypoint' && obj.keypoints && obj.keypoints.length) {
                obj.keypoints.forEach(k => {
                    const v = (k.v === undefined ? 2 : k.v);
                    ctx.save();
                    ctx.setLineDash([]);
                    ctx.beginPath(); ctx.arc(k.x, k.y, this.px(4), 0, Math.PI * 2);
                    if (v === 0) {
                        ctx.fillStyle = '#94A3B8';
                        ctx.globalAlpha = 0.45;
                    } else {
                        ctx.fillStyle = v === 1 ? '#F59E0B' : (selected ? '#ffffff' : classColor);
                    }
                    ctx.fill();
                    ctx.restore();
                });
                labelAt = [obj.keypoints[0].x, obj.keypoints[0].y];
            }
            ctx.setLineDash([]);
            if (labelAt && this.core.labelVisible(hovered, selected)) {
                let text = obj.label || 'object';
                if (obj.type === 'points') text += ` (${(obj.points || []).length})`;
                if (obj.type === 'obb') {
                    const angle = (obj.angle_deg !== undefined ? obj.angle_deg : 0);
                    text += ` \u2022 \u03b8=${Number(angle).toFixed(1)}\u00b0`;
                }
                if (obj.occluded) text += ' [OCC]';
                if (obj.attributes && Object.keys(obj.attributes).length) text += ' \u2022';
                this.drawLabel(ctx, text, labelAt[0], labelAt[1], selected, classColor, hovered);
            }
            if (capsuleText && labelAt) {
                this.drawCapsule(ctx, capsuleText, labelAt[0], labelAt[1] + this.px(6));
            }
            ctx.restore();
        }

        // Pending shapes
        ctx.save();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = this.px(2);
        ctx.setLineDash([this.px(5), this.px(4)]);
        if (this.previewBox) {
            const [x1, y1, x2, y2] = this.previewBox;
            ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
            ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            ctx.save();
            ctx.setLineDash([]);
            ctx.lineWidth = this.px(1.5);
            const arm = this.px(3);
            const sx = this.startPoint ? this.startPoint.x : x1;
            const sy = this.startPoint ? this.startPoint.y : y1;
            ctx.beginPath();
            ctx.moveTo(sx - arm, sy); ctx.lineTo(sx + arm, sy);
            ctx.moveTo(sx, sy - arm); ctx.lineTo(sx, sy + arm);
            ctx.stroke();
            ctx.restore();
            if (this.hoverPoint) {
                this.drawCapsule(ctx, `${Math.round(Math.abs(x2 - x1))}\u00d7${Math.round(Math.abs(y2 - y1))} px`,
                    this.hoverPoint.x + this.px(12), this.hoverPoint.y + this.px(12));
            }
        }
        if (this.previewEllipse) {
            const el = this.previewEllipse;
            ctx.save();
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.4)';
            ctx.lineWidth = this.px(1);
            ctx.setLineDash([this.px(3), this.px(3)]);
            ctx.strokeRect(el.cx - el.rx, el.cy - el.ry, el.rx * 2, el.ry * 2);
            ctx.restore();
            ctx.beginPath();
            ctx.ellipse(el.cx, el.cy, Math.max(0.1, el.rx), Math.max(0.1, el.ry), 0, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
            ctx.fill();
            ctx.stroke();
            if (this.hoverPoint) {
                this.drawCapsule(ctx, `${Math.round(el.rx * 2)}\u00d7${Math.round(el.ry * 2)} px`,
                    this.hoverPoint.x + this.px(12), this.hoverPoint.y + this.px(12));
            }
        }
        if (this.previewCuboid) {
            const p = this.previewCuboid;
            ctx.beginPath();
            ctx.moveTo(p[0][0], p[0][1]);
            [1, 2, 3].forEach(i => ctx.lineTo(p[i][0], p[i][1]));
            ctx.closePath();
            ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
            ctx.fill();
            [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([a, b]) => {
                ctx.beginPath(); ctx.moveTo(p[a][0], p[a][1]); ctx.lineTo(p[b][0], p[b][1]); ctx.stroke();
            });
            ctx.save();
            ctx.setLineDash([]);
            ctx.fillStyle = '#38bdf8';
            [0, 1, 2, 3].forEach(i => {
                const half = this.px(2);
                ctx.fillRect(p[i][0] - half, p[i][1] - half, half * 2, half * 2);
            });
            ctx.restore();
            if (this.hoverPoint) {
                this.drawCapsule(ctx,
                    `${Math.round(Math.abs(p[1][0] - p[0][0]))}\u00d7${Math.round(Math.abs(p[3][1] - p[0][1]))} px`,
                    this.hoverPoint.x + this.px(12), this.hoverPoint.y + this.px(12));
            }
        }
        const finishStroke = (points, closed) => {
            if (!points.length) return;
            const path = points.slice();
            if (this.hoverPoint) path.push([this.hoverPoint.x, this.hoverPoint.y]);
            if (closed && path.length >= 3) {
                ctx.save();
                ctx.setLineDash([]);
                ctx.beginPath();
                ctx.moveTo(path[0][0], path[0][1]);
                for (let i = 1; i < path.length; i++) ctx.lineTo(path[i][0], path[i][1]);
                ctx.closePath();
                ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
                ctx.fill();
                ctx.restore();
            }
            ctx.beginPath();
            ctx.moveTo(path[0][0], path[0][1]);
            for (let i = 1; i < path.length; i++) ctx.lineTo(path[i][0], path[i][1]);
            ctx.stroke();
            ctx.save();
            ctx.setLineDash([]);
            if (closed) {
                const snapping = points.length >= 3 && this.hoverPoint &&
                    Math.hypot(this.hoverPoint.x - points[0][0], this.hoverPoint.y - points[0][1]) <= this.px(12);
                if (snapping) {
                    ctx.beginPath();
                    ctx.arc(points[0][0], points[0][1], this.px(9), 0, Math.PI * 2);
                    ctx.strokeStyle = '#22C55E';
                    ctx.lineWidth = this.px(2);
                    ctx.stroke();
                }
                points.forEach((p, idx) => {
                    ctx.beginPath();
                    ctx.arc(p[0], p[1], this.px(idx === 0 ? 5.5 : 4.5), 0, Math.PI * 2);
                    ctx.fillStyle = idx === 0 ? '#22C55E' : '#38bdf8';
                    ctx.fill();
                });
            } else {
                points.forEach(p => {
                    const half = this.px(3);
                    ctx.fillStyle = '#38bdf8';
                    ctx.fillRect(p[0] - half, p[1] - half, half * 2, half * 2);
                });
            }
            ctx.restore();
        };
        finishStroke(this.polygonPoints, true);
        finishStroke(this.polylinePoints, false);
        if (this.pointsBuffer.length) {
            ctx.save();
            ctx.setLineDash([]);
            this.pointsBuffer.forEach(p => {
                ctx.beginPath(); ctx.arc(p[0], p[1], this.px(4.5), 0, Math.PI * 2);
                ctx.fillStyle = '#38BDF8'; ctx.fill();
                ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = this.px(1); ctx.stroke();
            });
            ctx.restore();
            const anchor = this.hoverPoint
                ? [this.hoverPoint.x, this.hoverPoint.y]
                : this.pointsBuffer[this.pointsBuffer.length - 1];
            this.drawCapsule(ctx, `${this.pointsBuffer.length} pts`,
                anchor[0] + this.px(12), anchor[1] + this.px(12));
        }
        ctx.restore();
    }

    drawHandles(ctx, handles, obj) {
        if (!handles || !handles.length) return;
        const pr = this.px(((this.core && this.core.pointRadius) ? this.core.pointRadius : 4));
        ctx.save();
        ctx.setLineDash([]);
        handles.forEach(h => {
            const x = (typeof h.x === 'number') ? h.x : (Array.isArray(h) ? h[0] : 0);
            const y = (typeof h.y === 'number') ? h.y : (Array.isArray(h) ? h[1] : 0);
            const isHovered = Boolean(this.hoveredHandle && obj &&
                this.hoveredHandle.id === obj.id && this.hoveredHandle.key === h.key);
            const isGrabbed = Boolean(this.drag && obj && this.drag.id === obj.id &&
                this.drag.handle && this.drag.handle.key === h.key);
            const isHole = typeof h.key === 'string' && h.key.indexOf('hole_') === 0;
            const isCuboidBack = Boolean(obj && obj.type === 'cuboid' &&
                typeof h.index === 'number' && h.index >= 4);

            if (obj && obj.type === 'polygon') {
                const r = (isHovered || isGrabbed) ? pr * 1.4 : pr;
                ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
                ctx.fillStyle = isHole
                    ? ((isHovered || isGrabbed) ? '#FBBF24' : '#F87171')
                    : ((isHovered || isGrabbed) ? '#38BDF8' : '#FFFFFF');
                ctx.fill();
                ctx.strokeStyle = (isHovered || isGrabbed) ? '#FFFFFF' : '#09090B';
                ctx.lineWidth = this.px((isHovered || isGrabbed) ? 2 : 1.5);
                ctx.stroke();
                return;
            }
            if (isCuboidBack) {
                ctx.beginPath(); ctx.arc(x, y, this.px(isGrabbed ? 5 : 4.5), 0, Math.PI * 2);
                ctx.fillStyle = isGrabbed ? '#FACC15' : '#38BDF8';
                ctx.fill();
                ctx.strokeStyle = '#09090B';
                ctx.lineWidth = this.px(1.5);
                ctx.stroke();
                return;
            }
            const half = this.px((isHovered || isGrabbed) ? 5 : 4);
            ctx.fillStyle = isGrabbed && obj && obj.type === 'cuboid' ? '#FACC15'
                : ((isHovered || isGrabbed) ? '#38BDF8' : '#FFFFFF');
            ctx.fillRect(x - half, y - half, half * 2, half * 2);
            ctx.strokeStyle = '#09090B';
            ctx.lineWidth = this.px(1.5);
            ctx.strokeRect(x - half, y - half, half * 2, half * 2);
            if (obj && obj.type === 'polyline' && h.index === 0) {
                ctx.beginPath(); ctx.arc(x, y, this.px(1.5), 0, Math.PI * 2);
                ctx.fillStyle = '#22C55E';
                ctx.fill();
            }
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
