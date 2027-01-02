/**
 * annotator_obb.js - Zero2YoloYard OBB (Oriented Bounding Box) Annotator
 * 
 * Provides interactive rendering, creation, rotation, resizing, and manipulation
 * of oriented bounding boxes on HTML5 canvas with seamless AnnotationCore integration.
 */

class ObbAnnotator {
    constructor(core) {
        this.core = core;
        this.selectedHandle = null; // 'rot', 'c0', 'c1', 'c2', 'c3', 'body'
        this.hoveredObbId = null;
        this.isInteracting = false;
        this.dragStartPoint = null;
        this.initialObbState = null;

        // Manual drawing of new OBB
        this.isDrawingNew = false;
        this.drawStartPoint = null;
        this.drawEndPoint = null;
        this.dragMoved = false;
        this._sortedCache = null;

        this.initEventListeners();
        this.initControls();
    }

    px(screenPx) {
        if (this.core && typeof this.core.screenToCanvasPx === 'function') {
            return this.core.screenToCanvasPx(screenPx);
        }
        return Math.max(0.5, screenPx / (this.core.zoom || 1.0));
    }

    toast(message, ms) {
        if (typeof window.showToast === 'function') window.showToast(message, ms || 2500);
    }

    // Cancel semantics: roll an in-progress drag back to its snapshot
    // (Esc / frame switch), discard an unfinished new-OBB drag.
    cancelCurrent() {
        if (this.isInteracting && this.initialObbState) {
            const obj = (this.core.annotations.objects || []).find(o => o.id === this.initialObbState.id);
            if (obj) {
                const snap = JSON.parse(JSON.stringify(this.initialObbState));
                Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                Object.assign(obj, snap);
            }
        }
        this.isInteracting = false;
        this.selectedHandle = null;
        this.dragStartPoint = null;
        this.initialObbState = null;
        this.dragMoved = false;
        this.isDrawingNew = false;
        this.drawStartPoint = null;
        this.drawEndPoint = null;
        this.hoveredObbId = null;
        if (this.core.canvas) this.core.canvas.style.cursor = 'default';
        this.syncControlsWithSelected();
        if (this.core) this.core.render();
    }

    // Nearest handle (rot/corners) of one OBB within radius, or null.
    nearestHandle(pt, obj) {
        const handles = this.getHandlePositions(obj);
        if (!handles) return null;
        const radius = this.px(10.0);
        let best = null, bestD2 = radius * radius;
        for (const k of ['rot', 'c0', 'c1', 'c2', 'c3']) {
            const dx = pt.x - handles[k].x, dy = pt.y - handles[k].y;
            const d2 = dx * dx + dy * dy;
            if (d2 <= bestD2) { bestD2 = d2; best = k; }
        }
        return best;
    }

    // Topmost-first objects, cached across mousemoves: validated by
    // array/element identity + z_order (see detection annotator).
    sortedDescCached() {
        const objects = this.core.annotations.objects || [];
        const cache = this._sortedCache;
        if (cache && cache.src === objects && cache.refs.length === objects.length &&
            cache.refs.every((o, i) => o === objects[i] && cache.zs[i] === objects[i].z_order)) {
            return cache.desc;
        }
        const desc = this.core.getSortedObjects().slice().reverse();
        this._sortedCache = {
            src: objects,
            refs: objects.slice(),
            zs: objects.map(o => o.z_order),
            desc
        };
        return desc;
    }

    clearHover() {
        this.hoveredObbId = null;
    }

    // Handle cursor mirroring mousedown's grab priority exactly: the
    // selected OBB's handles first, then the nearest handle of any
    // unselected OBB. Returns null when no handle is under the pointer.
    handleCursorAt(pt) {
        const selectedObj = this.getSelectedObject();
        if (selectedObj && selectedObj.type === 'obb') {
            const k = this.nearestHandle(pt, selectedObj);
            if (k === 'rot') return 'grab';
            if (k) return 'crosshair';
        }
        let bestHandle = null, bestD2 = Infinity;
        for (const o of this.sortedDescCached()) {
            if (o.type !== 'obb' || !o.points || o.points.length < 4) continue;
            if (selectedObj && o.id === selectedObj.id) continue;
            const k = this.nearestHandle(pt, o);
            if (!k) continue;
            const handles = this.getHandlePositions(o);
            const d2 = (pt.x - handles[k].x) ** 2 + (pt.y - handles[k].y) ** 2;
            if (d2 < bestD2) { bestD2 = d2; bestHandle = k; }
        }
        if (bestHandle === 'rot') return 'grab';
        if (bestHandle) return 'crosshair';
        return null;
    }

    // Cursor + hover from what's under the pointer (after mouseup).
    refreshCursor(pt) {
        if (!pt) return;
        const sorted = this.sortedDescCached();
        this.hoveredObbId = null;
        for (const o of sorted) {
            if (o.type === 'obb' && o.points && o.points.length >= 4 &&
                this.isPointInsidePolygon(pt, o.points)) {
                this.hoveredObbId = o.id;
                break;
            }
        }
        if (!this.core.canvas) return;
        const handleCursor = this.handleCursorAt(pt);
        if (handleCursor) { this.core.canvas.style.cursor = handleCursor; return; }
        const selectedObj = this.getSelectedObject();
        if (selectedObj && selectedObj.type === 'obb' && selectedObj.points &&
            this.isPointInsidePolygon(pt, selectedObj.points)) {
            this.core.canvas.style.cursor = 'move';
            return;
        }
        this.core.canvas.style.cursor = this.hoveredObbId ? 'move' : 'default';
    }

    initControls() {
        const self = this;

        $(document).off('input', '#obb-angle-slider').on('input', '#obb-angle-slider', function() {
            // Preview only while dragging; save once on change (was: history+POST per tick).
            const angle = parseFloat($(this).val());
            $('#obb-selected-angle-badge').text('θ = ' + angle.toFixed(1) + '°');
            self.setSelectedAngle(angle, false);
        });
        $(document).off('change', '#obb-angle-slider').on('change', '#obb-angle-slider', function() {
            self.setSelectedAngle(parseFloat($(this).val()), true);
        });

        $(document).off('click', '#btn-obb-straighten').on('click', '#btn-obb-straighten', function() {
            self.setSelectedAngle(0.0);
        });

        $(document).off('click', '#btn-obb-rot-90').on('click', '#btn-obb-rot-90', function() {
            self.adjustSelectedAngle(90.0);
        });

        $(document).off('click', '#btn-obb-rot-minus-5').on('click', '#btn-obb-rot-minus-5', function() {
            self.adjustSelectedAngle(-5.0);
        });

        $(document).off('click', '#btn-obb-rot-minus-1').on('click', '#btn-obb-rot-minus-1', function() {
            self.adjustSelectedAngle(-1.0);
        });

        $(document).off('click', '#btn-obb-rot-plus-1').on('click', '#btn-obb-rot-plus-1', function() {
            self.adjustSelectedAngle(1.0);
        });

        $(document).off('click', '#btn-obb-rot-plus-5').on('click', '#btn-obb-rot-plus-5', function() {
            self.adjustSelectedAngle(5.0);
        });
    }

    initEventListeners() {
        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible')) return;
            if (window.isSamModeActive || window.isLamModeActive || window.isTrueLamModeActive) return;

            if ((e.key === 'Delete' || e.key === 'Backspace') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.core.selectedObjectId) {
                    const idx = this.core.annotations.objects.findIndex(o => o.id === this.core.selectedObjectId);
                    if (idx !== -1) {
                        this.core.annotations.objects.splice(idx, 1);
                        this.core.selectedObjectId = null;
                        this.core.saveAnnotations();
                        this.updateSidebarList();
                        this.core.render();
                    }
                }
            } else if ((e.key === 'r' || e.key === 'R') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.core.selectedObjectId) {
                    this.adjustSelectedAngle(e.shiftKey ? -15.0 : 15.0);
                }
            } else if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.isInteracting) {
                    this.cancelCurrent();
                } else if (this.isDrawingNew) {
                    this.isDrawingNew = false;
                    this.drawStartPoint = null;
                    this.drawEndPoint = null;
                    this.core.render();
                } else if (this.core.selectedObjectId) {
                    this.core.selectedObjectId = null;
                    this.updateSidebarList();
                    this.core.render();
                }
            }
        });
    }

    getSelectedObject() {
        if (!this.core.selectedObjectId || !this.core.annotations.objects) return null;
        return this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
    }

    setSelectedAngle(angleDeg, commit = true) {
        const obj = this.getSelectedObject();
        if (!obj || obj.type !== 'obb') return;

        const normAngle = ((angleDeg % 180.0) + 180.0) % 180.0;
        obj.angle_deg = Math.round(normAngle * 10) / 10;
        if (!obj.obb) obj.obb = {};
        obj.obb.angle_deg = obj.angle_deg;

        // Recompute 4 corners around center
        const geom = this.computeGeometryFromCorners(obj.points);
        if (geom) {
            obj.points = this.buildCornersFromCenter(geom.cx, geom.cy, geom.w, geom.h, obj.angle_deg);
            obj.obb.corners = obj.points;
            obj.obb.cx = geom.cx;
            obj.obb.cy = geom.cy;
            obj.obb.w = geom.w;
            obj.obb.h = geom.h;
        }

        this.syncControlsWithSelected();
        if (commit) this.core.saveAnnotations();
        this.core.render();
    }

    adjustSelectedAngle(deltaDeg) {
        const obj = this.getSelectedObject();
        if (!obj || obj.type !== 'obb') return;
        const currentAngle = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
        this.setSelectedAngle(currentAngle + deltaDeg);
    }

    syncControlsWithSelected() {
        const obj = this.getSelectedObject();
        const hasObb = Boolean(obj && obj.type === 'obb');
        $('#obb-angle-slider').prop('disabled', !hasObb);
        $('#obb-tools-panel button').prop('disabled', !hasObb);
        const slider = $('#obb-angle-slider');
        const badge = $('#obb-selected-angle-badge');
        const dims = $('#obb-dims-info');
        const method = $('#obb-method-info');

        if (obj && obj.type === 'obb') {
            const angle = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
            slider.val(angle);
            badge.text(`θ = ${angle.toFixed(1)}°`);

            const geom = this.computeGeometryFromCorners(obj.points);
            if (geom) {
                dims.text(`W: ${Math.round(geom.w)}px | H: ${Math.round(geom.h)}px`);
            } else {
                dims.text('W: -- px | H: -- px');
            }
            method.text(`Method: ${obj.obb && obj.obb.method_used ? obj.obb.method_used : 'OBB'}`);
        } else {
            slider.val(0);
            badge.text('θ = 0.0°');
            dims.text('W: -- px | H: -- px');
            method.text('Method: --');
        }
    }

    computeGeometryFromCorners(corners) {
        if (!corners || corners.length < 4) return null;
        const p0 = corners[0], p1 = corners[1], p2 = corners[2], p3 = corners[3];
        const cx = (p0[0] + p1[0] + p2[0] + p3[0]) / 4.0;
        const cy = (p0[1] + p1[1] + p2[1] + p3[1]) / 4.0;

        const w = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
        const h = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);

        return { cx, cy, w, h };
    }

    buildCornersFromCenter(cx, cy, w, h, angleDeg) {
        const rad = (angleDeg * Math.PI) / 180.0;
        const ux = Math.cos(rad);
        const uy = Math.sin(rad);
        const vx = -uy;
        const vy = ux;

        const hw = 0.5 * w;
        const hh = 0.5 * h;

        return [
            [Math.round(cx - hw * ux - hh * vx), Math.round(cy - hw * uy - hh * vy)],
            [Math.round(cx + hw * ux - hh * vx), Math.round(cy + hw * uy - hh * vy)],
            [Math.round(cx + hw * ux + hh * vx), Math.round(cy + hw * uy + hh * vy)],
            [Math.round(cx - hw * ux + hh * vx), Math.round(cy - hw * uy + hh * vy)]
        ];
    }

    getHandlePositions(obj) {
        if (!obj || !obj.points || obj.points.length < 4) return null;
        const geom = this.computeGeometryFromCorners(obj.points);
        if (!geom) return null;

        const corners = obj.points;
        const angleDeg = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
        const rad = (angleDeg * Math.PI) / 180.0;

        // Top center along longitudinal orientation axis
        const rotDist = 0.5 * geom.h + this.px(24.0);
        const rx = geom.cx - rotDist * Math.sin(rad);
        const ry = geom.cy + rotDist * Math.cos(rad);

        return {
            center: { x: geom.cx, y: geom.cy },
            rot: { x: rx, y: ry },
            c0: { x: corners[0][0], y: corners[0][1] },
            c1: { x: corners[1][0], y: corners[1][1] },
            c2: { x: corners[2][0], y: corners[2][1] },
            c3: { x: corners[3][0], y: corners[3][1] },
            geom: geom
        };
    }

    onMouseDown(pt, e) {
        if (e.button !== 0) return; // Left click only

        // 1. Handles of the currently selected OBB (nearest wins).
        const selectedObj = this.getSelectedObject();
        if (selectedObj && selectedObj.type === 'obb') {
            const k = this.nearestHandle(pt, selectedObj);
            if (k) {
                this.selectedHandle = k;
                this.isInteracting = true;
                this.dragMoved = false;
                this.dragStartPoint = pt;
                this.initialObbState = JSON.parse(JSON.stringify(selectedObj));
                return;
            }
        }

        // 1.5 Handles of any other OBB: topmost-first (reverse z_order,
        // same order as hover), nearest handle overall.
        const sortedDesc = this.sortedDescCached();
        let bestHandle = null, bestHandleObj = null, bestHandleD2 = Infinity;
        for (const o of sortedDesc) {
            if (o.type !== 'obb' || !o.points || o.points.length < 4) continue;
            if (selectedObj && o.id === selectedObj.id) continue;
            const k = this.nearestHandle(pt, o);
            if (!k) continue;
            const handles = this.getHandlePositions(o);
            const d2 = (pt.x - handles[k].x) ** 2 + (pt.y - handles[k].y) ** 2;
            if (d2 < bestHandleD2) { bestHandleD2 = d2; bestHandle = k; bestHandleObj = o; }
        }
        if (bestHandleObj) {
            this.core.selectedObjectId = bestHandleObj.id;
            this.selectedHandle = bestHandle;
            this.isInteracting = true;
            this.dragMoved = false;
            this.dragStartPoint = pt;
            this.initialObbState = JSON.parse(JSON.stringify(bestHandleObj));
            this.syncControlsWithSelected();
            this.updateSidebarList();
            this.core.render();
            return;
        }

        // 2. Inside any existing OBB: topmost first (reverse z_order).
        let hitObj = null;
        for (const o of sortedDesc) {
            if (o.type === 'obb' && o.points && o.points.length >= 4 &&
                this.isPointInsidePolygon(pt, o.points)) {
                hitObj = o;
                break;
            }
        }

        if (hitObj) {
            this.core.selectedObjectId = hitObj.id;
            this.selectedHandle = 'body';
            this.isInteracting = true;
            this.dragMoved = false;
            this.dragStartPoint = pt;
            this.initialObbState = JSON.parse(JSON.stringify(hitObj));
            this.syncControlsWithSelected();
            this.updateSidebarList();
            this.core.render();
            return;
        }

        // 3. Clicked empty space: start manual OBB draw
        this.core.selectedObjectId = null;
        this.syncControlsWithSelected();
        this.updateSidebarList();

        const currentClass = typeof activeClass !== 'undefined' && activeClass ? activeClass : this.core.selectedClass;
        if (!currentClass) {
            if (typeof window.sysAlert === 'function') {
                window.sysAlert('Please select or create a class in the Class Registry first!', 'error');
            }
            return;
        }

        this.isDrawingNew = true;
        this.drawStartPoint = pt;
        this.drawEndPoint = pt;
        this.core.render();
    }

    onMouseMove(pt, e) {
        if (this.isInteracting && this.initialObbState) {
            this.hoveredObbId = null;
            this.core.canvas.style.cursor = 'grabbing';
            const obj = this.getSelectedObject();
            if (!obj) return;
            if (this.dragStartPoint &&
                Math.hypot(pt.x - this.dragStartPoint.x,
                           pt.y - this.dragStartPoint.y) <= 0.5) {
                // Within the moved threshold geometry must not change
                // (body/rotate/corner math rounds coords); restore the
                // snapshot if an earlier move already applied.
                if (this.dragMoved) {
                    const snap = JSON.parse(JSON.stringify(this.initialObbState));
                    Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                    Object.assign(obj, snap);
                    this.syncControlsWithSelected();
                    this.core.render();
                }
                return;
            }
            this.dragMoved = true;

            const initGeom = this.computeGeometryFromCorners(this.initialObbState.points);
            if (!initGeom) return;

            if (this.selectedHandle === 'body') {
                // Translate entire OBB
                const dx = pt.x - this.dragStartPoint.x;
                const dy = pt.y - this.dragStartPoint.y;

                obj.points = this.initialObbState.points.map(p => [
                    Math.round(p[0] + dx),
                    Math.round(p[1] + dy)
                ]);
                if (!obj.obb) obj.obb = {};
                obj.obb.cx = Math.round(initGeom.cx + dx);
                obj.obb.cy = Math.round(initGeom.cy + dy);
                obj.obb.corners = obj.points;

            } else if (this.selectedHandle === 'rot') {
                // Rotate OBB around its center
                const cx = initGeom.cx;
                const cy = initGeom.cy;
                const angleRad = Math.atan2(pt.y - cy, pt.x - cx);
                let angleDeg = (angleRad * 180.0 / Math.PI) - 90.0;
                angleDeg = ((angleDeg % 180.0) + 180.0) % 180.0;
                obj.angle_deg = Math.round(angleDeg * 10) / 10;
                if (!obj.obb) obj.obb = {};
                obj.obb.angle_deg = obj.angle_deg;

                obj.points = this.buildCornersFromCenter(cx, cy, initGeom.w, initGeom.h, obj.angle_deg);
                obj.obb.corners = obj.points;

            } else if (this.selectedHandle.startsWith('c')) {
                // Corner drag resize
                const cx = initGeom.cx;
                const cy = initGeom.cy;
                const angleDeg = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
                const rad = (angleDeg * Math.PI) / 180.0;
                const ux = Math.cos(rad);
                const uy = Math.sin(rad);
                const vx = -uy;
                const vy = ux;

                // Project mouse offset onto OBB local axes
                const dx = pt.x - cx;
                const dy = pt.y - cy;
                const localX = Math.abs(dx * ux + dy * uy);
                const localY = Math.abs(dx * vx + dy * vy);

                // Floor is min(10, original size): never inflate a small OBB.
                const newW = Math.max(Math.min(10.0, initGeom.w), localX * 2.0);
                const newH = Math.max(Math.min(10.0, initGeom.h), localY * 2.0);

                obj.points = this.buildCornersFromCenter(cx, cy, newW, newH, angleDeg);
                if (!obj.obb) obj.obb = {};
                obj.obb.w = Math.round(newW);
                obj.obb.h = Math.round(newH);
                obj.obb.corners = obj.points;
            }

            this.syncControlsWithSelected();
            this.core.render();
            return;
        }

        if (this.isDrawingNew) {
            this.hoveredObbId = null;
            this.drawEndPoint = pt;
            this.core.canvas.style.cursor = 'crosshair';
            this.core.render();
            return;
        }

        // Hover: topmost OBB under the pointer (reverse z_order, cached).
        const prevHovered = this.hoveredObbId;
        this.hoveredObbId = null;
        const sorted = this.sortedDescCached();
        for (let o of sorted) {
            if (o.type === 'obb' && o.points && o.points.length >= 4 &&
                this.isPointInsidePolygon(pt, o.points)) {
                this.hoveredObbId = o.id;
                break;
            }
        }

        // Hover cursor hints mirror mousedown: selected handles first,
        // then unselected OBB handles, then body.
        const handleCursor = this.handleCursorAt(pt);
        if (handleCursor) {
            this.core.canvas.style.cursor = handleCursor;
            if (prevHovered !== this.hoveredObbId) this.core.render();
            return;
        }
        const selectedObj = this.getSelectedObject();
        if (selectedObj && selectedObj.type === 'obb' && selectedObj.points &&
            this.isPointInsidePolygon(pt, selectedObj.points)) {
            this.core.canvas.style.cursor = 'move';
            if (prevHovered !== this.hoveredObbId) this.core.render();
            return;
        }

        this.core.canvas.style.cursor = this.hoveredObbId ? 'move' : 'default';
        if (prevHovered !== this.hoveredObbId) this.core.render();
    }

    onMouseUp(pt, e) {
        if (this.isInteracting) {
            const moved = this.dragMoved;
            this.isInteracting = false;
            this.selectedHandle = null;
            this.initialObbState = null;
            this.dragMoved = false;
            this.refreshCursor(pt);
            // No move: plain click on the body/handle — no save.
            if (moved) this.core.saveAnnotations();
            this.core.render();
            return;
        }

        if (this.isDrawingNew) {
            this.isDrawingNew = false;
            const p0 = this.drawStartPoint;
            const p1 = this.drawEndPoint;
            this.drawStartPoint = null;
            this.drawEndPoint = null;

            if (!p0 || !p1) return;

            const dx = Math.abs(p1.x - p0.x);
            const dy = Math.abs(p1.y - p0.y);
            if (Math.hypot(pt.x - p0.x, pt.y - p0.y) < 2) {
                // Plain click on empty space: silently cancel, no toast.
                this.refreshCursor(pt);
                this.core.render();
                return;
            }
            // Anti-misclick (both sides tiny) + anti-zero-area only: a
            // slender 200x5 OBB is legitimate, a 100x0 line is not.
            if (dx < 8 && dy < 8) {
                this.toast('OBB too small to create (drag a larger area).', 2200);
                this.refreshCursor(pt);
                this.core.render();
                return;
            }
            if (dx * dy <= 4) {
                this.toast(`OBB rejected: near-zero area (${Math.round(dx)}x${Math.round(dy)}).`, 2200);
                this.refreshCursor(pt);
                this.core.render();
                return;
            }

            const currentClass = typeof activeClass !== 'undefined' && activeClass ? activeClass : this.core.selectedClass;
            const x1 = Math.min(p0.x, p1.x);
            const y1 = Math.min(p0.y, p1.y);
            const x2 = Math.max(p0.x, p1.x);
            const y2 = Math.max(p0.y, p1.y);

            const corners = [
                [x1, y1], [x2, y1], [x2, y2], [x1, y2]
            ];
            const newId = 'obb_' + Date.now();
            const w = x2 - x1;
            const h = y2 - y1;

            const newObj = {
                id: newId,
                type: 'obb',
                label: currentClass,
                z_order: typeof this.core.nextZOrder === 'function' ? this.core.nextZOrder() : 0,
                attributes: {},
                occluded: false,
                points: corners,
                angle_deg: 0.0,
                obb: {
                    corners: corners,
                    cx: (x1 + x2) / 2.0,
                    cy: (y1 + y2) / 2.0,
                    w: w,
                    h: h,
                    angle_deg: 0.0,
                    method_used: 'MANUAL'
                }
            };

            this.core.annotations.objects.push(newObj);
            this.core.selectedObjectId = newId;
            this.refreshCursor(pt);
            this.core.saveAnnotations();
            this.syncControlsWithSelected();
            this.updateSidebarList();
            this.core.render();
        }
    }

    onContextMenu(pt, e) {
        // Deselect on right click
        this.core.selectedObjectId = null;
        this.syncControlsWithSelected();
        this.updateSidebarList();
        this.core.render();
    }

    isPointInsidePolygon(pt, vs) {
        let inside = false;
        for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
            const xi = vs[i][0], yi = vs[i][1];
            const xj = vs[j][0], yj = vs[j][1];
            const intersect = ((yi > pt.y) !== (yj > pt.y)) &&
                (pt.x < (xj - xi) * (pt.y - yi) / (yj - yi) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    updateSidebarList() {
        const countSpan = document.getElementById('obb-count');
        const listDiv = document.getElementById('obb-object-list');
        if (!listDiv) return;

        const objects = (this.core.annotations && this.core.annotations.objects) ? this.core.annotations.objects : [];
        const obbObjects = objects.filter(o => o.type === 'obb');
        if (countSpan) countSpan.textContent = obbObjects.length;

        listDiv.innerHTML = '';
        if (!obbObjects.length) {
            const empty = document.createElement('div');
            empty.className = 'text-muted small p-2';
            empty.textContent = 'No objects on this frame';
            listDiv.appendChild(empty);
        }
        obbObjects.forEach((obj, idx) => {
            const isSelected = obj.id === this.core.selectedObjectId;
            const item = document.createElement('div');
            item.className = `d-flex justify-content-between align-items-center p-2 mb-1 border rounded ${isSelected ? 'bg-surface-secondary text-main' : 'bg-surface text-main'}`;
            item.style.borderColor = isSelected ? 'var(--color-primary-accent)' : 'var(--border-color)';
            item.style.cursor = 'pointer';

            const name = document.createElement('span');
            name.className = 'font-weight-bold small';
            const angStr = obj.angle_deg !== undefined ? `${obj.angle_deg.toFixed(1)}°` : '0°';
            const methodTag = obj.obb && obj.obb.method_used ? ` [${obj.obb.method_used}]` : '';
            name.textContent = `#${idx + 1} [${obj.label || 'object'}] θ=${angStr}${methodTag}`;
            item.appendChild(name);

            const delBtn = document.createElement('button');
            delBtn.className = 'btn btn-sm btn-danger py-0 px-2';
            delBtn.innerHTML = '<i class="bi bi-trash"></i>';
            delBtn.onclick = (e) => {
                e.stopPropagation();
                const realIdx = this.core.annotations.objects.findIndex(o => o.id === obj.id);
                if (realIdx !== -1) {
                    this.core.annotations.objects.splice(realIdx, 1);
                    if (this.core.selectedObjectId === obj.id) {
                        this.core.selectedObjectId = null;
                        this.syncControlsWithSelected();
                    }
                    if (this.hoveredObbId === obj.id) this.hoveredObbId = null;
                    this.core.saveAnnotations();
                    this.updateSidebarList();
                    this.core.render();
                }
            };
            const controls = document.createElement('span');
            controls.className = 'd-flex align-items-center';
            if (this.core && typeof this.core.appendObjectActionButtons === 'function') {
                this.core.appendObjectActionButtons(controls, obj);
            }
            controls.appendChild(delBtn);
            item.appendChild(controls);

            item.onclick = () => {
                this.core.selectedObjectId = obj.id;
                this.syncControlsWithSelected();
                this.updateSidebarList();
                this.core.render();
            };

            listDiv.appendChild(item);
        });
        if (typeof window.renderAttributePanel === 'function') {
            window.renderAttributePanel(this.core.getSelectedObject ? this.core.getSelectedObject() : null);
        }
    }

    drawCapsule(ctx, text, x, y) {
        ctx.save();
        const fontSize = this.px(11);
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

    render(ctx, annotations, selectedObjectId) {
        const objects = (annotations.objects || []).slice()
            .sort((a, b) => ((a.z_order || 0) - (b.z_order || 0)));

        // 1. Render all OBB objects
        objects.forEach((obj, idx) => {
            if (obj.type !== 'obb' || !obj.points || obj.points.length < 4) return;

            const isSelected = obj.id === selectedObjectId;
            const isHovered = obj.id === this.hoveredObbId;
            const isDragging = isSelected && this.isInteracting;
            const corners = obj.points;
            const angleDeg = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;

            // Fill & border
            ctx.beginPath();
            ctx.moveTo(corners[0][0], corners[0][1]);
            for (let i = 1; i < 4; i++) {
                ctx.lineTo(corners[i][0], corners[i][1]);
            }
            ctx.closePath();

            const classColor = this.core.classColorFor(obj.label);
            const baseLw = (this.core && this.core.lineWidth) ? this.core.lineWidth : 2;
            if (isDragging) {
                ctx.fillStyle = 'rgba(56, 189, 248, 0.28)';
                ctx.strokeStyle = '#38BDF8';
                ctx.lineWidth = this.px(baseLw + 1);
            } else if (isSelected) {
                ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
                ctx.strokeStyle = '#38BDF8';
                ctx.lineWidth = this.px(baseLw + 1);
            } else if (isHovered) {
                ctx.fillStyle = this.core.colorWithAlpha(classColor, this.core.fillAlphaForState('hover', 0.60));
                ctx.strokeStyle = classColor;
                ctx.lineWidth = this.px(baseLw + 0.5);
            } else {
                ctx.fillStyle = this.core.colorWithAlpha(classColor, this.core.fillAlphaForState('default', 0.45));
                ctx.strokeStyle = classColor;
                ctx.lineWidth = this.px(baseLw);
            }
            ctx.setLineDash(isDragging && this.selectedHandle !== 'rot' ? [this.px(4), this.px(3)] : (obj.occluded ? [this.px(6), this.px(4)] : []));
            ctx.fill();
            ctx.stroke();
            ctx.setLineDash([]);

            // Orientation centerline & directional heading indicator
            const geom = this.computeGeometryFromCorners(corners);
            if (geom) {
                const rad = (angleDeg * Math.PI) / 180.0;
                const axisLen = 0.5 * geom.w;
                const x1 = geom.cx - axisLen * Math.cos(rad);
                const y1 = geom.cy - axisLen * Math.sin(rad);
                const x2 = geom.cx + axisLen * Math.cos(rad);
                const y2 = geom.cy + axisLen * Math.sin(rad);

                ctx.save();
                ctx.strokeStyle = isSelected ? '#38BDF8' : this.core.colorWithAlpha(classColor, 0.75);
                ctx.lineWidth = this.px(1.5);
                ctx.setLineDash([this.px(5), this.px(3)]);
                ctx.beginPath();
                ctx.moveTo(x1, y1);
                ctx.lineTo(x2, y2);
                ctx.stroke();
                ctx.restore();

                // Directional head indicator dot (yellow circle at front)
                ctx.beginPath();
                ctx.arc(x2, y2, this.px(isHovered && !isSelected ? 4.5 : 4), 0, 2 * Math.PI);
                ctx.fillStyle = '#FACC15';
                ctx.strokeStyle = '#09090B';
                ctx.lineWidth = this.px(1.0);
                ctx.fill();
                ctx.stroke();

                // Label pill badge on top corner
                const tagX = corners[0][0];
                const tagY = corners[0][1] - this.px(8);
                const methodTag = obj.obb && obj.obb.method_used ? ` (${obj.obb.method_used})` : '';
                const tagText = `${this.core.labelTextFor(obj, 'obb')} • θ=${angleDeg.toFixed(1)}°${methodTag}`;

                if (this.core.labelVisible(isHovered, isSelected)) {
                    ctx.save();
                    const fontSize = this.px(11);
                    ctx.font = `bold ${fontSize}px "JetBrains Mono", sans-serif`;
                    const textWidth = ctx.measureText(tagText).width;
                    const padX = this.px(5), padY = this.px(2);
                    const tagH = fontSize + padY * 2;
                    const tagW = textWidth + padX * 2;
                    ctx.fillStyle = isSelected ? 'rgba(2, 132, 199, 0.95)' : 'rgba(19, 23, 32, 0.90)';
                    ctx.fillRect(tagX, tagY - tagH, tagW, tagH);
                    if (isHovered && !isSelected) {
                        ctx.strokeStyle = '#FFFFFF';
                        ctx.lineWidth = this.px(1);
                        ctx.strokeRect(tagX, tagY - tagH, tagW, tagH);
                    }
                    ctx.fillStyle = '#F1F5F9';
                    ctx.fillText(tagText, tagX + padX, tagY - padY - this.px(2));
                    ctx.restore();
                }
            }

            // If selected, render handles
            if (isSelected) {
                const handles = this.getHandlePositions(obj);
                if (handles) {
                    const hRadius = this.px(((this.core && this.core.pointRadius) ? this.core.pointRadius : 4) + 1.5);

                    // Rotation stem line & handle
                    ctx.save();
                    ctx.strokeStyle = '#38BDF8';
                    ctx.lineWidth = this.px(1.5);
                    ctx.beginPath();
                    ctx.moveTo(handles.center.x, handles.center.y);
                    ctx.lineTo(handles.rot.x, handles.rot.y);
                    ctx.stroke();

                    const rotGrabbed = isDragging && this.selectedHandle === 'rot';
                    ctx.beginPath();
                    ctx.arc(handles.rot.x, handles.rot.y, this.px(rotGrabbed ? 8 : 6.5), 0, 2 * Math.PI);
                    ctx.fillStyle = '#FACC15';
                    ctx.strokeStyle = rotGrabbed ? '#FFFFFF' : '#09090B';
                    ctx.lineWidth = this.px(rotGrabbed ? 2 : 1.5);
                    ctx.fill();
                    ctx.stroke();
                    ctx.restore();

                    // Corner resize handles
                    const cKeys = ['c0', 'c1', 'c2', 'c3'];
                    cKeys.forEach((k, cIdx) => {
                        const pt = handles[k];
                        const grabbed = isDragging && this.selectedHandle === k;
                        ctx.beginPath();
                        ctx.arc(pt.x, pt.y, grabbed ? hRadius + this.px(1.5) : hRadius, 0, 2 * Math.PI);
                        ctx.fillStyle = '#38BDF8';
                        ctx.strokeStyle = grabbed ? '#FFFFFF' : '#09090B';
                        ctx.lineWidth = this.px(grabbed ? 2 : 1.5);
                        ctx.fill();
                        ctx.stroke();

                        // Corner index, centered in the handle
                        ctx.save();
                        const cornerFontSize = this.px(9);
                        ctx.font = `600 ${cornerFontSize}px "JetBrains Mono", monospace`;
                        ctx.fillStyle = '#FFFFFF';
                        ctx.textAlign = 'center';
                        ctx.textBaseline = 'middle';
                        ctx.fillText(`${cIdx + 1}`, pt.x, pt.y);
                        ctx.restore();
                    });

                    // Center move handle
                    const bodyGrabbed = isDragging && this.selectedHandle === 'body';
                    ctx.beginPath();
                    ctx.arc(handles.center.x, handles.center.y, this.px(bodyGrabbed ? 6 : 4.5), 0, 2 * Math.PI);
                    ctx.fillStyle = '#FFFFFF';
                    ctx.strokeStyle = bodyGrabbed ? '#FFFFFF' : '#38BDF8';
                    ctx.lineWidth = this.px(2.0);
                    ctx.fill();
                    ctx.stroke();

                    if (isDragging && this.selectedHandle === 'rot') {
                        this.drawCapsule(ctx, `\u03b8=${angleDeg.toFixed(1)}\u00b0`,
                            handles.center.x + this.px(12), handles.center.y + this.px(12));
                    }
                }
            }
        });

        // 2. Render live preview when drawing a new manual OBB
        if (this.isDrawingNew && this.drawStartPoint && this.drawEndPoint) {
            const p0 = this.drawStartPoint;
            const p1 = this.drawEndPoint;
            const x1 = Math.min(p0.x, p1.x);
            const y1 = Math.min(p0.y, p1.y);
            const x2 = Math.max(p0.x, p1.x);
            const y2 = Math.max(p0.y, p1.y);

            ctx.save();
            ctx.strokeStyle = '#38BDF8';
            ctx.lineWidth = this.px(2.0);
            ctx.setLineDash([this.px(5), this.px(3)]);
            ctx.fillStyle = 'rgba(56, 189, 248, 0.15)';
            ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.arc(p0.x, p0.y, this.px(3), 0, 2 * Math.PI);
            ctx.fillStyle = '#38BDF8';
            ctx.fill();
            ctx.restore();
            this.drawCapsule(ctx, `${Math.round(x2 - x1)}\u00d7${Math.round(y2 - y1)} px`,
                p1.x + this.px(12), p1.y + this.px(12));
        }
    }
}
