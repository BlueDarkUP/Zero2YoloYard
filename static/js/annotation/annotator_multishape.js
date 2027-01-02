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
        this.previewObb = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.drag = null;
        this.hoverPoint = null;
        this.hoveredObjectId = null;
        this.hoveredHandle = null; // { id, key, index }
        this._bboxCache = new WeakMap(); // obj -> { bbox, signature... }
        this._sortedCache = null;
        this._bboxNearCandidates = [];
        this._bboxNearCandidate = null;
        this.poseDelegate = (!this.isDedicatedMode && core && core.annotationType === 'mixed' && typeof PoseAnnotator === 'function')
            ? new PoseAnnotator(core, {
                embedded: true,
                isActive: () => this.isPoseToolActive(),
                onObjectsChanged: () => {
                    if (this.core && typeof this.core.updateSidebarList === 'function') {
                        this.core.updateSidebarList();
                    }
                }
            })
            : null;
        this.initObbControls();

        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if (window.__z2yCKeyPressed && String(e.key || '').toLowerCase() === 'c') return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible') || $('#pose-schema-modal').length) return;
            if (window.isSamModeActive || window.isLamModeActive || window.isTrueLamModeActive) return;
            const poseActive = this.isPoseToolActive();
            if (!poseActive && e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                this.finishCurrent(true);
            } else if (!poseActive && e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                this.cancelCurrent();
            } else if (!poseActive && (e.key === 'Delete' || e.key === 'Backspace') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.core.selectedObjectId) {
                    e.preventDefault();
                    this.deleteSelected();
                }
            } else if ((e.key === 'r' || e.key === 'R') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                const sel = this.core && this.core.getSelectedObject ? this.core.getSelectedObject() : null;
                if (sel && sel.type === 'obb') {
                    e.preventDefault();
                    this.adjustSelectedObbAngle(e.shiftKey ? -15.0 : 15.0);
                }
            } else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
                const toolKeys = { b: 'bbox', p: 'polygon', o: 'obb', g: 'keypoint', l: 'polyline', c: 'points', e: 'ellipse', k: 'cuboid', v: 'select' };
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

    toast(message, ms) {
        if (typeof window.showToast === 'function') window.showToast(message, ms || 2500);
    }

    get selectedKeypointIndex() {
        return this.poseDelegate ? this.poseDelegate.selectedKeypointIndex : null;
    }

    isPoseToolActive() {
        if (!this.poseDelegate) return false;
        if (this.tool === 'keypoint') return true;
        if (this.tool === 'select') {
            const sel = this.core && typeof this.core.getSelectedObject === 'function' ? this.core.getSelectedObject() : null;
            return Boolean(sel && sel.type === 'keypoint');
        }
        return false;
    }

    initObbControls() {
        const self = this;
        if (!document.getElementById('mixed-obb-tools-panel')) return;
        $(document).off('input.mixedObb', '#obb-angle-slider').on('input.mixedObb', '#obb-angle-slider', function() {
            const angle = parseFloat($(this).val());
            $('#obb-selected-angle-badge').text('\u03b8 = ' + angle.toFixed(1) + '\u00b0');
            self.setSelectedObbAngle(angle, false);
        });
        $(document).off('change.mixedObb', '#obb-angle-slider').on('change.mixedObb', '#obb-angle-slider', function() {
            self.setSelectedObbAngle(parseFloat($(this).val()), true);
        });
        $(document).off('click.mixedObb', '#btn-obb-straighten').on('click.mixedObb', '#btn-obb-straighten', () => self.setSelectedObbAngle(0.0));
        $(document).off('click.mixedObb', '#btn-obb-rot-90').on('click.mixedObb', '#btn-obb-rot-90', () => self.adjustSelectedObbAngle(90.0));
        $(document).off('click.mixedObb', '#btn-obb-rot-minus-5').on('click.mixedObb', '#btn-obb-rot-minus-5', () => self.adjustSelectedObbAngle(-5.0));
        $(document).off('click.mixedObb', '#btn-obb-rot-minus-1').on('click.mixedObb', '#btn-obb-rot-minus-1', () => self.adjustSelectedObbAngle(-1.0));
        $(document).off('click.mixedObb', '#btn-obb-rot-plus-1').on('click.mixedObb', '#btn-obb-rot-plus-1', () => self.adjustSelectedObbAngle(1.0));
        $(document).off('click.mixedObb', '#btn-obb-rot-plus-5').on('click.mixedObb', '#btn-obb-rot-plus-5', () => self.adjustSelectedObbAngle(5.0));
    }

    obbGeometryFromCorners(corners) {
        if (!corners || corners.length < 4) return null;
        const p0 = corners[0], p1 = corners[1], p2 = corners[2], p3 = corners[3];
        const cx = (p0[0] + p1[0] + p2[0] + p3[0]) / 4.0;
        const cy = (p0[1] + p1[1] + p2[1] + p3[1]) / 4.0;
        const w = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
        const h = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);
        return { cx, cy, w, h };
    }

    buildObbCorners(cx, cy, w, h, angleDeg) {
        const rad = (angleDeg * Math.PI) / 180.0;
        const ux = Math.cos(rad), uy = Math.sin(rad);
        const vx = -uy, vy = ux;
        const hw = 0.5 * w, hh = 0.5 * h;
        return [
            [Math.round(cx - hw * ux - hh * vx), Math.round(cy - hw * uy - hh * vy)],
            [Math.round(cx + hw * ux - hh * vx), Math.round(cy + hw * uy - hh * vy)],
            [Math.round(cx + hw * ux + hh * vx), Math.round(cy + hw * uy + hh * vy)],
            [Math.round(cx - hw * ux + hh * vx), Math.round(cy - hw * uy + hh * vy)]
        ];
    }

    setSelectedObbAngle(angleDeg, commit = true) {
        const obj = this.core && this.core.getSelectedObject ? this.core.getSelectedObject() : null;
        if (!obj || obj.type !== 'obb') return;
        const normAngle = ((angleDeg % 180.0) + 180.0) % 180.0;
        obj.angle_deg = Math.round(normAngle * 10) / 10;
        if (!obj.obb) obj.obb = {};
        obj.obb.angle_deg = obj.angle_deg;
        const geom = this.obbGeometryFromCorners(obj.points);
        if (geom) {
            obj.points = this.buildObbCorners(geom.cx, geom.cy, geom.w, geom.h, obj.angle_deg);
            obj.obb.corners = obj.points;
            obj.obb.cx = geom.cx;
            obj.obb.cy = geom.cy;
            obj.obb.w = geom.w;
            obj.obb.h = geom.h;
            this.invalidateBBoxCache(obj);
        }
        this.syncControlsWithSelected();
        if (commit) this.core.saveAnnotations();
        this.core.render();
    }

    adjustSelectedObbAngle(deltaDeg) {
        const obj = this.core && this.core.getSelectedObject ? this.core.getSelectedObject() : null;
        if (!obj || obj.type !== 'obb') return;
        const cur = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
        this.setSelectedObbAngle(cur + deltaDeg, true);
    }

    syncControlsWithSelected() {
        const obj = this.core && this.core.getSelectedObject ? this.core.getSelectedObject() : null;
        const hasObb = Boolean(obj && obj.type === 'obb');
        if (document.getElementById('mixed-obb-tools-panel')) {
            $('#obb-angle-slider').prop('disabled', !hasObb);
            $('#mixed-obb-tools-panel button').prop('disabled', !hasObb);
            if (hasObb) {
                const angle = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
                $('#obb-angle-slider').val(angle);
                $('#obb-selected-angle-badge').text(`\u03b8 = ${angle.toFixed(1)}\u00b0`);
                const geom = this.obbGeometryFromCorners(obj.points);
                $('#obb-dims-info').text(geom ? `W: ${Math.round(geom.w)}px | H: ${Math.round(geom.h)}px` : 'W: -- px | H: -- px');
                $('#obb-method-info').text(`Method: ${obj.obb && obj.obb.method_used ? obj.obb.method_used : 'OBB'}`);
            } else {
                $('#obb-angle-slider').val(0);
                $('#obb-selected-angle-badge').text('\u03b8 = 0.0\u00b0');
                $('#obb-dims-info').text('W: -- px | H: -- px');
                $('#obb-method-info').text('Method: --');
            }
        }
        if (this.poseDelegate && document.getElementById('pose-object-list')) {
            this.poseDelegate.updateVisibilityButtonsUI();
            this.poseDelegate.updateSidebarList();
        }
        if (typeof window.syncMixedAssistPanel === 'function') {
            window.syncMixedAssistPanel(this.tool);
        }
    }

    setTool(tool) {
        if (!tool) return;
        if (this.allowedTools && !this.allowedTools.includes(tool)) {
            tool = this.allowedTools[0];
        }
        this.cancelCurrent();
        if (tool !== 'keypoint' && this.poseDelegate) {
            this.poseDelegate.cancelCurrent();
        }
        this.tool = tool;
        $('.shape-tool-btn').removeClass('active btn-primary text-white').addClass('btn-outline-secondary');
        $(`.shape-tool-btn[data-tool="${tool}"]`).removeClass('btn-outline-secondary').addClass('active btn-primary text-white');
        if (typeof window.syncMixedAssistPanel === 'function') {
            window.syncMixedAssistPanel(tool);
        }
        if (typeof window.showToast === 'function') {
            const hints = {
                bbox: 'Drag to draw a bounding box',
                polygon: 'Click vertices, then Enter / right-click to close',
                obb: 'Drag to draw an oriented box; drag yellow knob or press R to rotate',
                keypoint: 'Use Add Skeleton, GKDT Point-Click, or TrueLAM Pose; press 0/1/2 for keypoint visibility',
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

    ringSignedArea(points) {
        let sum = 0;
        for (let i = 0; i < points.length; i++) {
            const a = points[i], b = points[(i + 1) % points.length];
            sum += a[0] * b[1] - b[0] * a[1];
        }
        return sum / 2;
    }

    finishCurrent(force = false) {
        // No selected class: never invent a ghost label; buffers stay
        // intact so selecting a class and finishing again still works.
        const cls = this.requireClass();
        if (!cls) return false;
        const objectCountBefore = (this.core.annotations.objects || []).length;
        if (this.polygonPoints.length >= 3) {
            // Degenerate ring (collinear / duplicate-collapsed): reject
            // and keep editing instead of committing a zero-area polygon.
            const distinct = [];
            for (const p of this.polygonPoints) {
                const last = distinct[distinct.length - 1];
                if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1e-6) distinct.push(p);
            }
            while (distinct.length > 1 &&
                   Math.hypot(distinct[0][0] - distinct[distinct.length - 1][0],
                              distinct[0][1] - distinct[distinct.length - 1][1]) <= 1e-6) {
                distinct.pop();
            }
            if (distinct.length < 3 || Math.abs(this.ringSignedArea(distinct)) <= 0.01) {
                // Prune duplicates so continued editing can actually fix
                // the ring instead of re-rejecting on the same points.
                this.polygonPoints = distinct.map(p => [p[0], p[1]]);
                this.toast('Polygon rejected: points are collinear or degenerate (zero area). Keep editing or press Esc to cancel.', 3000);
                this.core.render();
                return false;
            }
            // Same outer-ring rules as a vertex drag: no self-intersection
            // (a bowtie can have non-zero signed area) or fold-back spike.
            // Illegal rings keep editing and commit nothing.
            const ringResult = this.validateOuterRing({
                polygon: distinct.map(p => [p[0], p[1]]),
                points: distinct.map(p => [p[0], p[1]]),
                holes: []
            });
            if (!ringResult.ok) {
                this.polygonPoints = distinct.map(p => [p[0], p[1]]);
                this.toast(`Polygon rejected: ${ringResult.reason} Keep editing or press Esc to cancel.`, 3000);
                this.core.render();
                return false;
            }
            const obj = this.newObject('polygon', cls, { points: distinct.map(p => [p[0], p[1]]), polygon: distinct.map(p => [p[0], p[1]]) });
            this.commit(obj);
            this.polygonPoints = [];
        } else if (this.polylinePoints.length >= 2) {
            let hasDuplicate = false, totalLength = 0;
            for (let i = 1; i < this.polylinePoints.length; i++) {
                const d = Math.hypot(this.polylinePoints[i][0] - this.polylinePoints[i - 1][0],
                                     this.polylinePoints[i][1] - this.polylinePoints[i - 1][1]);
                if (d <= 1e-6) hasDuplicate = true;
                totalLength += d;
            }
            if (hasDuplicate || totalLength <= 1e-6) {
                // Prune the duplicates so the kept editing session is not
                // trapped re-rejecting on the same buffer forever.
                const pruned = [];
                for (const p of this.polylinePoints) {
                    const last = pruned[pruned.length - 1];
                    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1e-6) pruned.push([p[0], p[1]]);
                }
                this.polylinePoints = pruned;
                this.toast('Polyline rejected: duplicate consecutive points removed. Keep editing, then finish again, or press Esc to cancel.', 3000);
                this.core.render();
                return false;
            }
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
        return (this.core.annotations.objects || []).length > objectCountBefore;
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
        // Cancel semantics: a drag in progress rolls back to its snapshot
        // (Esc / tool switch / frame switch all land here), so no
        // half-moved geometry is left behind unsaved.
        if (this.drag && this.drag.snapshot) {
            const obj = (this.core.annotations.objects || []).find(o => o.id === this.drag.id);
            if (obj) {
                const snap = JSON.parse(JSON.stringify(this.drag.snapshot));
                Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                Object.assign(obj, snap);
                this.invalidateBBoxCache(obj);
            }
        }
        this.polygonPoints = [];
        this.polylinePoints = [];
        this.pointsBuffer = [];
        this.startPoint = null;
        this.previewBox = null;
        this.previewObb = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.pendingObject = null;
        this.drag = null;
        this.hoveredObjectId = null;
        this.hoveredHandle = null;
        this.hoverPoint = null;
        this._bboxNearCandidates = [];
        this._bboxNearCandidate = null;
        if (this.core && this.core.canvas) {
            this.core.canvas.style.cursor = this.tool === 'select' ? 'default' : 'crosshair';
        }
        this.syncControlsWithSelected();
        if (this.core) this.core.render();
    }

    clearHover() {
        this.hoveredObjectId = null;
        this.hoveredHandle = null;
    }

    // The real outer ring: when points/polygon mirrors disagree in
    // length, the longer ring wins — a short stale mirror must not
    // shadow the real ring. Equal length: `polygon` is canonical.
    polygonRing(obj) {
        if (!obj) return null;
        const pts = Array.isArray(obj.points) ? obj.points : null;
        const poly = Array.isArray(obj.polygon) ? obj.polygon : null;
        let ring = null;
        if (pts && poly) ring = pts.length > poly.length ? pts : poly;
        else ring = poly || pts;
        return (ring && ring.length >= 3) ? ring : null;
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

    invalidateBBoxCache(obj) {
        if (obj) this._bboxCache.delete(obj);
    }

    // Cached objectBBox: hover hit-testing must not rescan every vertex
    // of every object per mousemove. Keyed by object identity (WeakMap)
    // and validated against the geometry references/lengths (plus the
    // scalar ellipse/bbox values), so replaced arrays — frame load,
    // undo, translate, import — miss naturally. In-place vertex edits
    // go through resizeObject/translateObject/cancel rollback, which
    // invalidate explicitly.
    objectBBox(obj) {
        if (!obj) return null;
        const cached = this._bboxCache.get(obj);
        if (cached &&
            cached.type === obj.type &&
            cached.points === obj.points &&
            cached.pointsLen === (Array.isArray(obj.points) ? obj.points.length : -1) &&
            cached.polygon === obj.polygon &&
            cached.polygonLen === (Array.isArray(obj.polygon) ? obj.polygon.length : -1) &&
            cached.bboxRef === obj.bbox &&
            cached.bboxVals === (Array.isArray(obj.bbox) ? obj.bbox.join(',') : '') &&
            cached.ellipse === obj.ellipse &&
            cached.ellipseVals === (obj.ellipse
                ? [obj.ellipse.cx, obj.ellipse.cy, obj.ellipse.rx, obj.ellipse.ry, obj.ellipse.rotation || 0].join(',')
                : '') &&
            cached.keypoints === obj.keypoints &&
            cached.keypointsLen === (Array.isArray(obj.keypoints) ? obj.keypoints.length : -1)) {
            return cached.bbox;
        }
        const bbox = this.computeObjectBBox(obj);
        this._bboxCache.set(obj, {
            bbox,
            type: obj.type,
            points: obj.points,
            pointsLen: Array.isArray(obj.points) ? obj.points.length : -1,
            polygon: obj.polygon,
            polygonLen: Array.isArray(obj.polygon) ? obj.polygon.length : -1,
            bboxRef: obj.bbox,
            bboxVals: Array.isArray(obj.bbox) ? obj.bbox.join(',') : '',
            ellipse: obj.ellipse,
            ellipseVals: obj.ellipse
                ? [obj.ellipse.cx, obj.ellipse.cy, obj.ellipse.rx, obj.ellipse.ry, obj.ellipse.rotation || 0].join(',')
                : '',
            keypoints: obj.keypoints,
            keypointsLen: Array.isArray(obj.keypoints) ? obj.keypoints.length : -1
        });
        return bbox;
    }

    // Topmost-first objects, cached across mousemoves (see detection
    // annotator): validated by array/element identity + z_order.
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

    // Round a resized axis without breaking the size floor or inflating
    // past the original size when clamped at that floor (see detection).
    roundResizeAxis(lo, hi, minSize, origSize, movingLo) {
        const rlo = Math.round(lo), rhi = Math.round(hi);
        const width = hi - lo, rWidth = rhi - rlo;
        if (width <= minSize + 1e-9 && (rWidth < minSize || rWidth > origSize)) {
            return [lo, hi];
        }
        if (rWidth < minSize) {
            return movingLo
                ? [rhi - Math.ceil(minSize), rhi]
                : [rlo, rlo + Math.ceil(minSize)];
        }
        return [rlo, rhi];
    }

    computeObjectBBox(obj) {
        // Fast min/max loop: no intermediate arrays / spread, so hover
        // coarse-filtering stays cheap on many-vertex objects.
        const bboxOfPoints = (pts) => {
            let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
            for (let i = 0; i < pts.length; i++) {
                const x = pts[i][0], y = pts[i][1];
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
            return [minX, minY, maxX, maxY];
        };
        if (obj.type === 'ellipse' && obj.ellipse) {
            const cx = +obj.ellipse.cx || 0, cy = +obj.ellipse.cy || 0;
            const rx = +obj.ellipse.rx || 0, ry = +obj.ellipse.ry || 0;
            const t = (obj.ellipse.rotation || 0) * Math.PI / 180;
            const ex = Math.sqrt((rx * Math.cos(t)) ** 2 + (ry * Math.sin(t)) ** 2);
            const ey = Math.sqrt((rx * Math.sin(t)) ** 2 + (ry * Math.cos(t)) ** 2);
            return [cx - ex, cy - ey, cx + ex, cy + ey];
        }
        // Point-geometry types: derive from the points themselves (a stored
        // bbox may be front-face-only / stale and would coarse-reject
        // cuboid side faces or moved vertices).
        if (obj.type === 'polygon') {
            const ring = this.polygonRing(obj);
            if (ring) return bboxOfPoints(ring);
        } else if ((obj.type === 'cuboid' || obj.type === 'obb' ||
                    obj.type === 'polyline' || obj.type === 'points') &&
                   Array.isArray(obj.points) && obj.points.length) {
            return bboxOfPoints(obj.points);
        }
        if (obj.bbox && obj.bbox.length === 4) return obj.bbox.map(Number);
        if (Array.isArray(obj.points) && obj.points.length) return bboxOfPoints(obj.points);
        if (obj.keypoints && obj.keypoints.length) {
            let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
            for (const k of obj.keypoints) {
                const x = +k.x, y = +k.y;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
            return [minX, minY, maxX, maxY];
        }
        return null;
    }

    hitTest(pt) {
        const objects = this.sortedDescCached();
        // Every object whose bbox is within handle radius, topmost first:
        // hover probes handles among exactly these (plus the selected
        // object), mirroring mousedown. The bbox scan always completes
        // (cached bboxes make it cheap); the expensive precise test runs
        // only until the topmost body hit is found.
        this._bboxNearCandidate = null;
        this._bboxNearCandidates = [];
        const handlePad = this.px(10);
        const pad = this.px(3);
        let hit = null;
        for (const obj of objects) {
            const bbox = this.objectBBox(obj);
            if (!bbox) continue;
            if (pt.x >= bbox[0] - handlePad && pt.x <= bbox[2] + handlePad &&
                pt.y >= bbox[1] - handlePad && pt.y <= bbox[3] + handlePad) {
                if (!this._bboxNearCandidate) this._bboxNearCandidate = obj;
                this._bboxNearCandidates.push(obj);
            }
            if (hit) continue;
            const inBBox = pt.x >= bbox[0] - pad && pt.x <= bbox[2] + pad && pt.y >= bbox[1] - pad && pt.y <= bbox[3] + pad;
            if (!inBBox) continue;
            if (obj.type === 'polygon') {
                const ring = this.polygonRing(obj);
                if (!ring) continue;
                if (!this.pointInPolygon(pt, ring)) continue;
                const inHole = (obj.holes || []).some(hole =>
                    hole && hole.length >= 3 && this.pointInPolygon(pt, hole));
                if (!inHole) hit = obj;
            } else if (obj.type === 'polyline' && obj.points && obj.points.length >= 2) {
                if (this.distanceToPolyline(pt, obj.points) <= this.px(7)) hit = obj;
            } else if (obj.type === 'points' && obj.points && obj.points.length) {
                for (const p of obj.points) {
                    if (Math.hypot(pt.x - p[0], pt.y - p[1]) <= this.px(10)) { hit = obj; break; }
                }
            } else if (obj.type === 'ellipse' && obj.ellipse) {
                const el = obj.ellipse;
                const rx = Math.max(0.1, +el.rx) + pad, ry = Math.max(0.1, +el.ry) + pad;
                const t = (+(el.rotation || 0)) * Math.PI / 180;
                const dx = pt.x - (+el.cx), dy = pt.y - (+el.cy);
                const lx = dx * Math.cos(t) + dy * Math.sin(t);
                const ly = -dx * Math.sin(t) + dy * Math.cos(t);
                if ((lx * lx) / (rx * rx) + (ly * ly) / (ry * ry) <= 1) hit = obj;
            } else if (obj.type === 'cuboid' && obj.points && obj.points.length >= 8) {
                // All 6 faces (front/back/top/bottom/left/right), so the
                // visible side/top faces are clickable, not just front/back.
                const p = obj.points;
                const faces = [
                    [p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]],
                    [p[0], p[1], p[5], p[4]], [p[3], p[2], p[6], p[7]],
                    [p[0], p[3], p[7], p[4]], [p[1], p[2], p[6], p[5]]
                ];
                for (const face of faces) {
                    if (this.pointInPolygon(pt, face)) { hit = obj; break; }
                }
            } else if (obj.type === 'obb' && obj.points && obj.points.length >= 4) {
                if (this.pointInPolygon(pt, obj.points)) hit = obj;
            } else if (obj.type === 'keypoint' && obj.keypoints && obj.keypoints.length) {
                for (const k of obj.keypoints) {
                    if (Math.hypot(pt.x - k.x, pt.y - k.y) <= this.px(10)) { hit = obj; break; }
                }
            } else if (obj.type === 'bbox' || obj.type === 'cuboid') {
                hit = obj;
            }
        }
        return hit;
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
            // Handles sit on the rotated axes, not the axis-aligned box.
            const t = (+(el.rotation || 0)) * Math.PI / 180;
            const cos = Math.cos(t), sin = Math.sin(t);
            const at = (lx, ly) => ({ x: cx + lx * cos - ly * sin, y: cy + lx * sin + ly * cos });
            const defs = [
                ['left', -rx, 0, 'ew-resize'], ['right', rx, 0, 'ew-resize'],
                ['top', 0, -ry, 'ns-resize'], ['bottom', 0, ry, 'ns-resize'],
                ['tl', -rx, -ry, 'nwse-resize'], ['tr', rx, -ry, 'nesw-resize'],
                ['br', rx, ry, 'nwse-resize'], ['bl', -rx, ry, 'nesw-resize']
            ];
            defs.forEach(([key, lx, ly, cursor]) => {
                const pos = at(lx, ly);
                handles.push({ key, x: pos.x, y: pos.y, cursor });
            });
        } else if (obj.type === 'cuboid' && Array.isArray(obj.points) && obj.points.length >= 8) {
            obj.points.forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'crosshair' });
            });
        } else if (obj.type === 'obb' && Array.isArray(obj.points) && obj.points.length >= 4) {
            const geom = this.obbGeometryFromCorners(obj.points);
            if (geom) {
                const rad = ((obj.angle_deg !== undefined ? obj.angle_deg : 0.0) * Math.PI) / 180.0;
                const rotDist = 0.5 * geom.h + this.px(24.0);
                handles.push({
                    key: 'rot',
                    x: geom.cx - rotDist * Math.sin(rad),
                    y: geom.cy + rotDist * Math.cos(rad),
                    cursor: 'grab'
                });
            }
            obj.points.forEach((p, i) => {
                handles.push({ key: `vertex_${i}`, index: i, x: p[0], y: p[1], cursor: 'nwse-resize' });
            });
        }
        return handles;
    }

    getHandleAt(pt, obj) {
        if (!obj) return null;
        const radius = this.px(10.0);
        const r2 = radius * radius;
        // Point-geometry handles are scanned in place (nearest wins);
        // building a handle object per vertex on every mousemove is what
        // made hover expensive on many-vertex polygons.
        const scanPoints = (pts, keyPrefix, cursor, extra) => {
            let bestIndex = -1, bestD2 = r2;
            for (let i = 0; i < pts.length; i++) {
                const dx = pt.x - pts[i][0], dy = pt.y - pts[i][1];
                const d2 = dx * dx + dy * dy;
                if (d2 <= bestD2) { bestD2 = d2; bestIndex = i; }
            }
            if (bestIndex < 0) return null;
            return Object.assign({
                key: `${keyPrefix}${bestIndex}`, index: bestIndex,
                x: pts[bestIndex][0], y: pts[bestIndex][1], cursor
            }, extra || {});
        };
        if (obj.type === 'polygon' && this.polygonRing(obj)) {
            let best = scanPoints(this.polygonRing(obj), 'vertex_', 'crosshair');
            (obj.holes || []).forEach((hole, h) => {
                if (!hole || hole.length < 3) return;
                const cand = scanPoints(hole, `hole_${h}_`, 'crosshair', { holeIndex: h });
                if (cand) {
                    const d2 = (pt.x - cand.x) ** 2 + (pt.y - cand.y) ** 2;
                    if (!best || d2 <= (pt.x - best.x) ** 2 + (pt.y - best.y) ** 2) best = cand;
                }
            });
            return best;
        }
        if (obj.type === 'polyline' && Array.isArray(obj.points)) {
            return scanPoints(obj.points, 'vertex_', 'crosshair');
        }
        if (obj.type === 'points' && Array.isArray(obj.points)) {
            return scanPoints(obj.points, 'point_', 'move');
        }
        if (obj.type === 'obb' && Array.isArray(obj.points) && obj.points.length >= 4) {
            const geom = this.obbGeometryFromCorners(obj.points);
            if (geom) {
                const rad = ((obj.angle_deg !== undefined ? obj.angle_deg : 0.0) * Math.PI) / 180.0;
                const rotDist = 0.5 * geom.h + this.px(24.0);
                const rx = geom.cx - rotDist * Math.sin(rad);
                const ry = geom.cy + rotDist * Math.cos(rad);
                if ((pt.x - rx) ** 2 + (pt.y - ry) ** 2 <= r2) {
                    return { key: 'rot', x: rx, y: ry, cursor: 'grab' };
                }
            }
            return scanPoints(obj.points, 'vertex_', 'nwse-resize');
        }
        if (obj.type === 'cuboid' && Array.isArray(obj.points)) {
            return scanPoints(obj.points, 'vertex_', 'crosshair');
        }
        const handles = this.getObjectHandles(obj);
        let best = null, bestD2 = r2;
        for (const h of handles) {
            const dx = pt.x - h.x, dy = pt.y - h.y;
            const d2 = dx * dx + dy * dy;
            if (d2 <= bestD2) { bestD2 = d2; best = h; }
        }
        return best;
    }

    // Nearest handle among the given candidate objects only.
    findHandleAmong(pt, candidates) {
        let best = null, bestOwner = null, bestD2 = Infinity;
        for (const obj of candidates) {
            if (!obj) continue;
            const h = this.getHandleAt(pt, obj);
            if (!h) continue;
            const d2 = (pt.x - h.x) ** 2 + (pt.y - h.y) ** 2;
            if (d2 < bestD2) { bestD2 = d2; best = h; bestOwner = obj; }
        }
        return best ? { handle: best, owner: bestOwner } : null;
    }

    // Validate a hole ring against its polygon (same rules as the
    // segmentation annotator): area > 0.01, no self-intersection, strictly
    // inside the outer ring without touching it, no clash with other holes.
    // Image bounds are not required: a hole inside an out-of-image outer
    // ring is still valid. `excludeHoleIndex` skips the ring being edited.
    segmentsCross(a, b, c, d) {
        const orient = (p, q, r) => {
            const v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
            return Math.abs(v) < 1e-9 ? 0 : (v > 0 ? 1 : -1);
        };
        const onSeg = (p, q, r) =>
            q[0] >= Math.min(p[0], r[0]) - 1e-9 && q[0] <= Math.max(p[0], r[0]) + 1e-9 &&
            q[1] >= Math.min(p[1], r[1]) - 1e-9 && q[1] <= Math.max(p[1], r[1]) + 1e-9;
        const o1 = orient(a, b, c), o2 = orient(a, b, d), o3 = orient(c, d, a), o4 = orient(c, d, b);
        if (o1 !== o2 && o3 !== o4) return true;
        return (o1 === 0 && onSeg(a, c, b)) || (o2 === 0 && onSeg(a, d, b)) ||
               (o3 === 0 && onSeg(c, a, d)) || (o4 === 0 && onSeg(c, b, d));
    }

    // Validate an outer ring after a vertex drag: finite distinct
    // vertices, area above epsilon, no self-intersection (touching a
    // non-adjacent edge counts), no fold-back spike, and every hole
    // still legal against the new outline. Runs on mouseup only; edge
    // bbox prechecks keep the O(n^2) pair scan cheap on large rings.
    validateOuterRing(obj) {
        const fail = (reason) => ({ ok: false, reason });
        const ring = this.polygonRing(obj);
        if (!ring) return fail('Polygon needs at least 3 points.');
        for (const p of ring) {
            if (!Number.isFinite(Number(p[0])) || !Number.isFinite(Number(p[1]))) {
                return fail('Polygon points must be finite coordinates.');
            }
        }
        if (Math.abs(this.ringSignedArea(ring)) <= 0.01) {
            return fail('Polygon area is too small (degenerate outline).');
        }
        const n = ring.length;
        const edges = [];
        for (let i = 0; i < n; i++) {
            const a = ring[i], b = ring[(i + 1) % n];
            if (Math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-6) {
                return fail('Polygon has duplicate consecutive points.');
            }
            edges.push({
                a, b,
                minX: Math.min(a[0], b[0]), maxX: Math.max(a[0], b[0]),
                minY: Math.min(a[1], b[1]), maxY: Math.max(a[1], b[1])
            });
        }
        for (let i = 0; i < n; i++) {
            const prev = ring[(i + n - 1) % n], cur = ring[i], next = ring[(i + 1) % n];
            const v1x = prev[0] - cur[0], v1y = prev[1] - cur[1];
            const v2x = next[0] - cur[0], v2y = next[1] - cur[1];
            const cross = v1x * v2y - v1y * v2x;
            const dot = v1x * v2x + v1y * v2y;
            if (Math.abs(cross) <= 1e-9 && dot > 0) {
                return fail('Polygon outline folds back on itself.');
            }
        }
        for (let i = 0; i < n; i++) {
            for (let j = i + 1; j < n; j++) {
                const adjacent = (j === i + 1) || (i === 0 && j === n - 1);
                if (adjacent) continue;
                const e1 = edges[i], e2 = edges[j];
                if (e1.maxX < e2.minX || e2.maxX < e1.minX ||
                    e1.maxY < e2.minY || e2.maxY < e1.minY) continue;
                if (this.segmentsCross(e1.a, e1.b, e2.a, e2.b)) {
                    return fail('Polygon outline must not self-intersect.');
                }
            }
        }
        const holes = obj.holes || [];
        for (let h = 0; h < holes.length; h++) {
            if (!holes[h] || holes[h].length < 3) continue;
            const result = this.validateHoleRing(holes[h], obj, h);
            if (!result.ok) return fail(`Hole no longer fits inside the polygon: ${result.reason}`);
        }
        return { ok: true, reason: '' };
    }

    validateHoleRing(rawPoints, target, excludeHoleIndex) {
        const fail = (reason) => ({ ok: false, reason, points: [] });
        if (!target || !this.polygonRing(target)) return fail('Select a polygon annotation first to add an interior hole.');
        const outer = this.polygonRing(target);
        // Same dedupe semantics as the segmentation annotator's
        // validateHole: consecutive and closing duplicates within 1e-6
        // are removed before every other check, and the cleaned ring
        // is returned as `points`.
        const points = [];
        for (const p of (rawPoints || [])) {
            const pt = [Number(p[0]), Number(p[1])];
            if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
                return fail('Hole points must be finite coordinates.');
            }
            const last = points[points.length - 1];
            if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) > 1e-6) points.push(pt);
        }
        while (points.length > 1 &&
               Math.hypot(points[0][0] - points[points.length - 1][0],
                          points[0][1] - points[points.length - 1][1]) <= 1e-6) {
            points.pop();
        }
        if (points.length < 3) return fail('A hole needs at least 3 distinct points.');
        if (Math.abs(this.ringSignedArea(points)) <= 0.01) {
            return fail('Hole area is too small (degenerate outline).');
        }
        const edgesOf = (ring) => ring.map((p, i) => [p, ring[(i + 1) % ring.length]]);
        const segDist = (p, a, b) => this.distanceToSegment({ x: p[0], y: p[1] }, a, b);
        const segsCross = (a, b, c, d) => this.segmentsCross(a, b, c, d);
        const holeEdges = edgesOf(points);
        for (let i = 0; i < holeEdges.length; i++) {
            for (let j = i + 1; j < holeEdges.length; j++) {
                const adjacent = (j === i + 1) || (i === 0 && j === holeEdges.length - 1);
                if (!adjacent && segsCross(holeEdges[i][0], holeEdges[i][1], holeEdges[j][0], holeEdges[j][1])) {
                    return fail('Hole outline must not self-intersect.');
                }
            }
        }
        const outerEdges = edgesOf(outer);
        for (const p of points) {
            for (const e of outerEdges) {
                if (segDist(p, e[0], e[1]) <= 1e-6) return fail('Hole points must not touch the polygon outline.');
            }
            if (!this.pointInPolygon({ x: p[0], y: p[1] }, outer)) {
                return fail('Every hole point must lie strictly inside the polygon.');
            }
        }
        for (const he of holeEdges) {
            for (const oe of outerEdges) {
                if (segsCross(he[0], he[1], oe[0], oe[1])) {
                    return fail('Hole outline must not cross or touch the polygon outline.');
                }
            }
        }
        const holes = target.holes || [];
        for (let h = 0; h < holes.length; h++) {
            if (h === excludeHoleIndex) continue;
            const hole = holes[h];
            if (!hole || hole.length < 3) continue;
            for (const he of holeEdges) {
                for (const oe of edgesOf(hole)) {
                    if (segsCross(he[0], he[1], oe[0], oe[1])) {
                        return fail('Hole must not intersect an existing hole.');
                    }
                }
            }
            if (points.some(p => this.pointInPolygon({ x: p[0], y: p[1] }, hole)) ||
                hole.some(p => this.pointInPolygon({ x: p[0], y: p[1] }, points))) {
                return fail('Hole must not contain or be contained by an existing hole.');
            }
        }
        return { ok: true, reason: '', points };
    }

    // Cursor from tool + what's under the pointer (used after mouseup so
    // it does not stay stuck on the drag cursor / 'default').
    // Handle-grab candidates, shared by mousedown / hover / refresh so
    // the cursor always matches what a click would grab: the selected
    // object plus (select tool only) every bbox-near object, topmost
    // first. Bbox coarse-filtering (cached) keeps this cheap.
    handleCandidates(selObj, nearList) {
        const candidates = [];
        if (selObj) candidates.push(selObj);
        if (this.tool === 'select') {
            for (const obj of nearList || []) {
                if (!selObj || obj.id !== selObj.id) candidates.push(obj);
            }
        }
        return candidates;
    }

    collectBboxNear(pt) {
        const pad = this.px(10);
        const near = [];
        for (const obj of this.sortedDescCached()) {
            const bb = this.objectBBox(obj);
            if (bb && pt.x >= bb[0] - pad && pt.x <= bb[2] + pad &&
                pt.y >= bb[1] - pad && pt.y <= bb[3] + pad) {
                near.push(obj);
            }
        }
        return near;
    }

    refreshCursor(pt) {
        if (!this.core.canvas || !pt) return;
        const selObj = this.core.getSelectedObject ? this.core.getSelectedObject() : null;
        let hit = null;
        let near = [];
        if (this.tool === 'select') {
            hit = this.hitTest(pt);
            near = this._bboxNearCandidates;
        }
        const found = this.findHandleAmong(pt, this.handleCandidates(selObj, near));
        if (found && found.handle.cursor) {
            this.core.canvas.style.cursor = found.handle.cursor;
        } else if (this.tool === 'select') {
            this.core.canvas.style.cursor = hit ? 'move' : 'default';
        } else {
            this.core.canvas.style.cursor = 'crosshair';
        }
    }

    onMouseDown(pt, e) {
        if (e.button === 1 || this.core.isSpacePressed) return;
        if (this.poseDelegate && (this.tool === 'keypoint'
            || this.poseDelegate.isGkdtModeActive
            || this.poseDelegate.isPlacingNewInstance
            || this.poseDelegate.isFreeformAdding
            || (this.tool === 'select' && this.poseDelegate.hitTestKeypoint(pt, 10)))) {
            this.poseDelegate.onMouseDown(pt, e);
            if (typeof this.core.updateSidebarList === 'function') this.core.updateSidebarList();
            return;
        }
        if (e.detail === 2) { this.finishCurrent(true); return; }
        this.hoverPoint = pt;

        // Handles: with a drawing tool only the selected object's handles
        // may grab the click (an unselected object's vertex must not hijack
        // the stroke); with the select tool the nearest handle among
        // bbox-near objects wins.
        const selObj = this.core.getSelectedObject();
        let handleHit = null;
        if (this.tool === 'select') {
            handleHit = this.findHandleAmong(
                pt, this.handleCandidates(selObj, this.collectBboxNear(pt)));
        } else if (selObj) {
            const h = this.getHandleAt(pt, selObj);
            if (h) handleHit = { handle: h, owner: selObj };
        }
        if (handleHit) {
            const obj = handleHit.owner;
            this.core.selectedObjectId = obj.id;
            this.drag = {
                mode: 'resize',
                id: obj.id,
                handle: handleHit.handle,
                snapshot: JSON.parse(JSON.stringify(obj)),
                start: { x: pt.x, y: pt.y },
                moved: false
            };
            this.core.updateSidebarList();
            this.core.render();
            return;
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
        } else if (this.tool === 'obb') {
            this.previewObb = [pt.x, pt.y, pt.x, pt.y];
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
        if (this.poseDelegate && (this.tool === 'keypoint'
            || this.poseDelegate.isDraggingPoint
            || this.poseDelegate.isGkdtModeActive
            || this.poseDelegate.isPlacingNewInstance
            || this.poseDelegate.isFreeformAdding)) {
            this.poseDelegate.onMouseMove(pt, e);
            return;
        }
        if (this.drag) {
            const dx = pt.x - this.drag.start.x;
            const dy = pt.y - this.drag.start.y;
            const obj = this.core.annotations.objects.find(o => o.id === this.drag.id);
            if (Math.hypot(dx, dy) <= 0.5) {
                // Within the moved threshold geometry must not change
                // (resize/translate rounding alone would shift fractional
                // coords on a plain click). Restore the snapshot if an
                // earlier move already applied.
                if (this.drag.moved && obj && this.drag.snapshot) {
                    const snap = JSON.parse(JSON.stringify(this.drag.snapshot));
                    Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                    Object.assign(obj, snap);
                    this.invalidateBBoxCache(obj);
                    this.core.render();
                }
                return;
            }
            this.drag.moved = true;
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
            // Handle candidates mirror mousedown exactly: selected plus
            // (select tool) every bbox-near object collected by hitTest's
            // cached-bbox coarse scan — so the cursor never promises a
            // grab the click would not make, or vice versa.
            const prevObjectId = this.hoveredObjectId;
            const prevHandle = this.hoveredHandle;
            const hit = this.hitTest(pt);
            this.hoveredObjectId = hit ? hit.id : null;
            const selObj = this.core.getSelectedObject();
            const candidates = this.handleCandidates(selObj, this._bboxNearCandidates);
            const found = this.findHandleAmong(pt, candidates);
            const hoverHandle = found ? found.handle : null;
            this.hoveredHandle = found
                ? { id: found.owner.id, key: hoverHandle.key, index: hoverHandle.index }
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
            const handleChanged = (prevHandle === null) !== (this.hoveredHandle === null) ||
                (prevHandle && this.hoveredHandle &&
                 (prevHandle.id !== this.hoveredHandle.id ||
                  prevHandle.key !== this.hoveredHandle.key ||
                  prevHandle.index !== this.hoveredHandle.index));
            if (prevObjectId !== this.hoveredObjectId || handleChanged) {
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
        } else if (this.tool === 'obb') {
            this.previewObb = [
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
        if (this.poseDelegate && (this.tool === 'keypoint' || this.poseDelegate.isDraggingPoint)) {
            this.poseDelegate.onMouseUp(pt, e);
            return;
        }
        if (this.drag) {
            const drag = this.drag;
            this.drag = null;
            let rolledBack = false;
            // A dragged hole vertex must leave a legal hole, and a dragged
            // outer-ring vertex must leave a legal outline (no
            // self-intersection, area above epsilon, holes still fitting)
            // — checked even when the polygon has no holes. Otherwise the
            // whole drag rolls back to the snapshot and nothing is saved.
            if (drag.moved && drag.handle && typeof drag.handle.key === 'string' &&
                (drag.handle.key.indexOf('hole_') === 0 ||
                 drag.handle.key.indexOf('vertex_') === 0)) {
                const obj = (this.core.annotations.objects || []).find(o => o.id === drag.id);
                let result = null, what = 'Polygon';
                if (obj && drag.handle.key.indexOf('hole_') === 0) {
                    what = 'Hole';
                    const hole = (obj.holes || [])[drag.handle.holeIndex];
                    result = hole
                        ? this.validateHoleRing(hole, obj, drag.handle.holeIndex)
                        : { ok: false, reason: 'Hole no longer exists.' };
                } else if (obj && obj.type === 'polygon') {
                    result = this.validateOuterRing(obj);
                }
                if (result && !result.ok && obj && drag.snapshot) {
                    const snap = JSON.parse(JSON.stringify(drag.snapshot));
                    Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                    Object.assign(obj, snap);
                    this.invalidateBBoxCache(obj);
                    rolledBack = true;
                    this.toast(`${what} edit rejected: ${result.reason}`, 3000);
                }
            }
            if (drag.moved && !rolledBack) {
                this.core.saveAnnotations();
                if (typeof this.core.onAnnotationsChanged === 'function') {
                    this.core.onAnnotationsChanged(this.core.annotations);
                }
            }
            this.refreshCursor(pt);
            this.core.updateSidebarList();
            this.core.render();
            return;
        }
        if (!this.startPoint) { this.refreshCursor(pt); return; }
        const cls = this.getSelectedClass();
        if (!cls) { this.cancelCurrent(); return; }
        // Degenerate guard is anti-misclick + anti-zero-area only: a long
        // thin shape (200x5) is legitimate, a 100x0 line is not.
        const displacement = Math.hypot(pt.x - this.startPoint.x, pt.y - this.startPoint.y);
        const degenerate = (w, h, what, misclick) => {
            if (displacement < 2) {
                // Plain click: silently cancel, no too-small toast.
                return true;
            }
            if (w < misclick && h < misclick) {
                this.toast(`${what} too small to create (drag a larger area).`, 2200);
                return true;
            }
            if (w * h <= 4) {
                this.toast(`${what} rejected: near-zero area (${Math.round(w)}x${Math.round(h)}).`, 2200);
                return true;
            }
            return false;
        };
        if (this.tool === 'bbox' && this.previewBox) {
            const [x1, y1, x2, y2] = this.previewBox;
            if (!degenerate(x2 - x1, y2 - y1, 'Bounding box', 4)) {
                this.commit(this.newObject('bbox', cls, { bbox: [x1, y1, x2, y2] }));
            }
        } else if (this.tool === 'obb' && this.previewObb) {
            const [x1, y1, x2, y2] = this.previewObb;
            if (!degenerate(x2 - x1, y2 - y1, 'OBB', 8)) {
                const corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
                this.commit(this.newObject('obb', cls, {
                    points: corners,
                    angle_deg: 0.0,
                    obb: {
                        corners: corners,
                        cx: (x1 + x2) / 2.0,
                        cy: (y1 + y2) / 2.0,
                        w: x2 - x1,
                        h: y2 - y1,
                        angle_deg: 0.0,
                        method_used: 'MANUAL'
                    }
                }));
            }
        } else if (this.tool === 'ellipse' && this.previewEllipse) {
            const el = this.previewEllipse;
            if (!degenerate(el.rx * 2, el.ry * 2, 'Ellipse', 5)) {
                this.commit(this.newObject('ellipse', cls, {
                    ellipse: { cx: el.cx, cy: el.cy, rx: Math.max(0.5, el.rx), ry: Math.max(0.5, el.ry), rotation: 0 },
                    points: [[el.cx, el.cy]], rotation: 0
                }));
            }
        } else if (this.tool === 'cuboid' && this.previewCuboid) {
            const pts = this.previewCuboid;
            const frontW = Math.abs(pts[1][0] - pts[0][0]);
            const frontH = Math.abs(pts[3][1] - pts[0][1]);
            if (!degenerate(frontW, frontH, 'Cuboid front face', 8)) {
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
        this.previewObb = null;
        this.previewEllipse = null;
        this.previewCuboid = null;
        this.refreshCursor(pt);
        this.core.render();
    }

    onContextMenu(pt, e) {
        if (this.poseDelegate && this.tool === 'keypoint') {
            this.poseDelegate.onContextMenu(pt, e);
            return;
        }
        if (this.polygonPoints.length || this.polylinePoints.length || this.pointsBuffer.length) {
            this.finishCurrent(true);
        }
    }

    resizeObject(obj, snapshot, handle, pt) {
        if (!obj || !snapshot || !handle) return;
        this.invalidateBBoxCache(obj);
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

            // Floor is min(4, original size): resizing must not inflate an
            // already-smaller object up to 4px.
            const minW = Math.min(4, maxX - minX);
            const minH = Math.min(4, maxY - minY);
            if (key === 'tl' || key === 'bl' || key === 'lm') x1 = Math.min(x1, x2 - minW);
            if (key === 'tr' || key === 'br' || key === 'rm') x2 = Math.max(x2, x1 + minW);
            if (key === 'tl' || key === 'tr' || key === 'tm') y1 = Math.min(y1, y2 - minH);
            if (key === 'bl' || key === 'br' || key === 'bm') y2 = Math.max(y2, y1 + minH);
            const [rx1, rx2] = this.roundResizeAxis(
                Math.min(x1, x2), Math.max(x1, x2), minW, maxX - minX,
                key === 'tl' || key === 'bl' || key === 'lm');
            const [ry1, ry2] = this.roundResizeAxis(
                Math.min(y1, y2), Math.max(y1, y2), minH, maxY - minY,
                key === 'tl' || key === 'tr' || key === 'tm');
            obj.bbox = [rx1, ry1, rx2, ry2];
        } else if (obj.type === 'polygon' && key.indexOf('hole_') === 0) {
            const hole = (obj.holes || [])[handle.holeIndex];
            if (hole && handle.index >= 0 && handle.index < hole.length) {
                hole[handle.index] = [Math.round(pt.x), Math.round(pt.y)];
            }
        } else if ((obj.type === 'polygon' || obj.type === 'polyline') &&
                   (Array.isArray(obj.points) || Array.isArray(obj.polygon))) {
            const idx = handle.index;
            // Same ring choice as polygonRing()/handles: a short `points`
            // mirror must not shadow the real `polygon` ring.
            const ring = obj.type === 'polygon'
                ? (this.polygonRing(obj) || obj.points || obj.polygon)
                : obj.points;
            if (ring && idx !== undefined && idx >= 0 && idx < ring.length) {
                ring[idx] = [Math.round(pt.x), Math.round(pt.y)];
                if (obj.type === 'polygon' && Array.isArray(obj.points) && Array.isArray(obj.polygon)) {
                    const mirror = ring === obj.points ? obj.polygon : obj.points;
                    if (mirror.length === ring.length) {
                        mirror[idx] = [Math.round(pt.x), Math.round(pt.y)];
                    } else if (ring === obj.polygon) {
                        obj.points = ring.map(q => [q[0], q[1]]);
                    } else {
                        obj.polygon = ring.map(q => [q[0], q[1]]);
                    }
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
            // Project the pointer into the ellipse's rotated local frame.
            const t = (+(el.rotation || 0)) * Math.PI / 180;
            const dx = pt.x - cx, dy = pt.y - cy;
            const lx = dx * Math.cos(t) + dy * Math.sin(t);
            const ly = -dx * Math.sin(t) + dy * Math.cos(t);
            // Absolute floor 0.5: rounding must never collapse a radius
            // to 0, even when the original radius was already below 0.5.
            const minRx = Math.max(0.5, Math.min(2, Math.abs(rx)));
            const minRy = Math.max(0.5, Math.min(2, Math.abs(ry)));
            if (key === 'left' || key === 'right') {
                rx = Math.max(minRx, Math.abs(lx));
            } else if (key === 'top' || key === 'bottom') {
                ry = Math.max(minRy, Math.abs(ly));
            } else if (key === 'tl' || key === 'tr' || key === 'br' || key === 'bl') {
                rx = Math.max(minRx, Math.abs(lx));
                ry = Math.max(minRy, Math.abs(ly));
            }
            obj.ellipse = Object.assign({}, el, {
                rx: Math.max(0.5, Math.round(rx)),
                ry: Math.max(0.5, Math.round(ry))
            });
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

                    const origW = Math.max(front[1][0], front[2][0]) - Math.min(front[0][0], front[3][0]);
                    const origH = Math.max(front[2][1], front[3][1]) - Math.min(front[0][1], front[1][1]);
                    const minW = Math.min(4, origW), minH = Math.min(4, origH);
                    if (idx === 0 || idx === 3) minX = Math.min(minX, maxX - minW);
                    if (idx === 1 || idx === 2) maxX = Math.max(maxX, minX + minW);
                    if (idx === 0 || idx === 1) minY = Math.min(minY, maxY - minH);
                    if (idx === 2 || idx === 3) maxY = Math.max(maxY, minY + minH);
                    const [left, right] = this.roundResizeAxis(
                        Math.min(minX, maxX), Math.max(minX, maxX), minW, origW,
                        idx === 0 || idx === 3);
                    const [top, bottom] = this.roundResizeAxis(
                        Math.min(minY, maxY), Math.max(minY, maxY), minH, origH,
                        idx === 0 || idx === 1);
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
            const geom = this.obbGeometryFromCorners(snapshot.points);
            if (!geom) return;
            if (key === 'rot') {
                const angleRad = Math.atan2(pt.y - geom.cy, pt.x - geom.cx);
                let angleDeg = (angleRad * 180.0 / Math.PI) - 90.0;
                angleDeg = ((angleDeg % 180.0) + 180.0) % 180.0;
                obj.angle_deg = Math.round(angleDeg * 10) / 10;
                obj.points = this.buildObbCorners(geom.cx, geom.cy, geom.w, geom.h, obj.angle_deg);
                if (!obj.obb) obj.obb = {};
                obj.obb.angle_deg = obj.angle_deg;
                obj.obb.corners = obj.points;
                obj.obb.cx = geom.cx;
                obj.obb.cy = geom.cy;
                obj.obb.w = geom.w;
                obj.obb.h = geom.h;
                this.syncControlsWithSelected();
            } else {
                const angleDeg = obj.angle_deg !== undefined ? obj.angle_deg : 0.0;
                const rad = (angleDeg * Math.PI) / 180.0;
                const ux = Math.cos(rad), uy = Math.sin(rad);
                const vx = -uy, vy = ux;
                const dx = pt.x - geom.cx, dy = pt.y - geom.cy;
                const newW = Math.max(Math.min(10.0, geom.w), Math.abs(dx * ux + dy * uy) * 2.0);
                const newH = Math.max(Math.min(10.0, geom.h), Math.abs(dx * vx + dy * vy) * 2.0);
                obj.points = this.buildObbCorners(geom.cx, geom.cy, newW, newH, angleDeg);
                if (!obj.obb) obj.obb = {};
                obj.obb.w = Math.round(newW);
                obj.obb.h = Math.round(newH);
                obj.obb.corners = obj.points;
                this.syncControlsWithSelected();
            }
        }
    }

    translateObject(obj, snapshot, dx, dy) {
        this.invalidateBBoxCache(obj);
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
            if (obj.type === 'polygon' && this.polygonRing(snapshot)) {
                // Translate the ring polygonRing() selects (the longer /
                // real one) and sync the mirror to it. Translating both
                // independently and then overwriting points with polygon
                // would destroy a longer points ring.
                const moved = this.polygonRing(snapshot).map(move);
                obj.points = moved.map(q => [q[0], q[1]]);
                obj.polygon = moved;
            } else {
                if (snapshot.points) obj.points = snapshot.points.map(move);
                if (snapshot.polygon) obj.polygon = snapshot.polygon.map(move);
            }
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
        const fontSize = this.px(11);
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
                const ebb = this.objectBBox(obj);
                labelAt = ebb ? [ebb[0], ebb[1]] : [+el.cx - +el.rx, +el.cy - +el.ry];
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
                const angle = (obj.angle_deg !== undefined ? obj.angle_deg : 0.0);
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
                const geom = this.obbGeometryFromCorners(obj.points);
                if (geom) {
                    const rad = (angle * Math.PI) / 180.0;
                    const hx = 0.5 * geom.w * Math.cos(rad), hy = 0.5 * geom.w * Math.sin(rad);
                    ctx.save();
                    ctx.strokeStyle = selected ? '#38BDF8' : this.core.colorWithAlpha(classColor, 0.75);
                    ctx.lineWidth = this.px(1.5);
                    ctx.setLineDash([this.px(5), this.px(3)]);
                    ctx.beginPath();
                    ctx.moveTo(geom.cx - hx, geom.cy - hy);
                    ctx.lineTo(geom.cx + hx, geom.cy + hy);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.beginPath();
                    ctx.arc(geom.cx + hx, geom.cy + hy, this.px(4), 0, Math.PI * 2);
                    ctx.fillStyle = '#FACC15';
                    ctx.strokeStyle = '#09090B';
                    ctx.lineWidth = this.px(1);
                    ctx.fill();
                    ctx.stroke();
                    if (selected) {
                        const rotDist = 0.5 * geom.h + this.px(24.0);
                        const rx = geom.cx - rotDist * Math.sin(rad);
                        const ry = geom.cy + rotDist * Math.cos(rad);
                        ctx.strokeStyle = '#38BDF8';
                        ctx.lineWidth = this.px(1.5);
                        ctx.beginPath();
                        ctx.moveTo(geom.cx, geom.cy);
                        ctx.lineTo(rx, ry);
                        ctx.stroke();
                        ctx.beginPath();
                        ctx.arc(rx, ry, this.px(dragging && this.drag.handle && this.drag.handle.key === 'rot' ? 8 : 6.5), 0, Math.PI * 2);
                        ctx.fillStyle = '#FACC15';
                        ctx.strokeStyle = '#09090B';
                        ctx.lineWidth = this.px(1.5);
                        ctx.fill();
                        ctx.stroke();
                    }
                    ctx.restore();
                }
                labelAt = [obj.points[0][0], obj.points[0][1]];
                if (dragging && this.drag.handle && this.drag.handle.key === 'rot') {
                    capsuleText = `\u03b8=${Number(angle).toFixed(1)}\u00b0`;
                }
                if (selected) this.drawHandles(ctx, this.getObjectHandles(obj), obj);
            } else if (obj.type === 'keypoint' && obj.keypoints && obj.keypoints.length) {
                if (this.poseDelegate) continue;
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
        if (this.previewObb) {
            const [x1, y1, x2, y2] = this.previewObb;
            ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
            ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            if (this.hoverPoint) {
                this.drawCapsule(ctx, `OBB ${Math.round(Math.abs(x2 - x1))}\u00d7${Math.round(Math.abs(y2 - y1))} px`,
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
        if (this.poseDelegate) {
            this.poseDelegate.render(ctx, annotations, selectedId);
        }
    }

    drawHandles(ctx, handles, obj) {
        if (!handles || !handles.length) return;
        const pr = this.px(((this.core && this.core.pointRadius) ? this.core.pointRadius : 4));
        ctx.save();
        ctx.setLineDash([]);
        handles.forEach(h => {
            if (h.key === 'rot') return;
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
