// SegmentationAnnotator
class SegmentationAnnotator {
    // options.headless: paint-engine-only instance (mixed mode shares
    // finishBrushStroke / closeHole / validation through one); DOM
    // buttons and keyboard stay with the owning annotator.
    constructor(core, options = {}) {
        this.core = core;
        this.headless = Boolean(options.headless);
        this.currentPolygonPoints = [];
        this.currentHolePoints = [];
        this.hoverPoint = null;
        this.hoveredVertexIndex = null;
        this.hoveredVertexTarget = null;
        this.holeTargetId = null;
        this.paintTargetId = null;
        this.draggedVertexIndex = null;
        this.draggedVertexTarget = null; // { ring: 'outer'|'hole', holeIndex: h, index: i }
        this.draggedVertexSnapshot = null; // { objId, ring, holeIndex, index, point }
        this.hoveredPolygonId = null;
        this.hoveredVertexPoint = null; // { objId, x, y } nearest vertex of hovered polygon
        this.polygonDragObjectId = null;

        this.activeTool = 'manual';
        this.brushRadius = 15;
        this.isPainting = false;
        this.brushStrokePoints = [];

        this.isDraggingPolygon = false;
        this.polygonDragStartPoint = null;
        this.polygonInitialVertices = null;
        this.polygonInitialHoles = null;
        this.draggedVertexStartPt = null;
        this.draggedVertexMoved = false;
        this.polygonDragMoved = false;
        this._bboxCache = new WeakMap(); // obj -> { polygon, len, bbox }
        this._sortedCache = null;

        if (this.headless) return;
        $(document).on('click', '#btn-brush-tool', (e) => {
            e.stopPropagation();
            this.activeTool = (this.activeTool === 'brush') ? 'manual' : 'brush';
            this.updateToolUI();
            this.core.render();
        });
        $(document).on('click', '#btn-eraser-tool', (e) => {
            e.stopPropagation();
            this.activeTool = (this.activeTool === 'eraser') ? 'manual' : 'eraser';
            this.updateToolUI();
            this.core.render();
        });
        $(document).on('click', '#btn-add-hole', (e) => {
            e.stopPropagation();
            const selectedObj = this.core.annotations.objects ? this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId) : null;
            if (!selectedObj || selectedObj.type !== 'polygon') {
                if (typeof window.showToast === 'function') {
                    window.showToast("Select a polygon annotation first to add an interior hole.", 2500);
                } else {
                    window.sysAlert("Select a polygon annotation first to add an interior hole.", "warning");
                }
                return;
            }
            this.activeTool = (this.activeTool === 'add_hole') ? 'manual' : 'add_hole';
            this.holeTargetId = (this.activeTool === 'add_hole') ? selectedObj.id : null;
            this.currentHolePoints = [];
            this.updateToolUI();
            this.core.render();
        });
        $(document).on('input', '#brush-size-slider', (e) => {
            this.brushRadius = parseInt($(e.target).val());
            $('#brush-size-val').text(this.brushRadius + 'px');
            this.core.render();
        });

        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible')) return;
            if (window.isSamModeActive || window.isLamModeActive || window.isTrueLamModeActive) return;

            if ((e.key === 'u' || e.key === 'U') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                const target = e.shiftKey ? 'eraser' : 'brush';
                this.activeTool = (this.activeTool === target) ? 'manual' : target;
                this.updateToolUI();
                this.core.render();
            } else if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.activeTool === 'add_hole' && this.currentHolePoints.length >= 3) {
                    this.closeHole();
                } else {
                    this.closePolygon();
                }
            } else if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.draggedVertexTarget !== null || this.isDraggingPolygon) {
                    // Dragging wins over painting / hole / selection:
                    // cancelCurrent rolls the drag back to its snapshot.
                    this.cancelCurrent();
                } else if (this.isPainting) {
                    this.isPainting = false;
                    this.brushStrokePoints = [];
                    this.core.render();
                } else if (this.currentHolePoints.length > 0) {
                    this.currentHolePoints = [];
                    this.core.render();
                } else if (this.currentPolygonPoints.length > 0) {
                    this.currentPolygonPoints = [];
                    this.core.render();
                } else if (this.core.selectedObjectId) {
                    this.core.selectedObjectId = null;
                    this.core.updateSidebarList();
                    this.core.render();
                }
            } else if ((e.key === 'Delete' || e.key === 'Backspace') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.currentHolePoints.length > 0) {
                    this.currentHolePoints.pop();
                    this.core.render();
                    return;
                }
                if (this.currentPolygonPoints.length > 0) {
                    this.currentPolygonPoints.pop();
                    this.core.render();
                    return;
                }
                if (this.hoveredVertexTarget && this.core.selectedObjectId) {
                    const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
                    if (selectedObj) {
                        if (this.hoveredVertexTarget.ring === 'hole' && selectedObj.holes) {
                            const hole = selectedObj.holes[this.hoveredVertexTarget.holeIndex];
                            if (hole) {
                                hole.splice(this.hoveredVertexTarget.index, 1);
                                if (hole.length < 3) {
                                    selectedObj.holes.splice(this.hoveredVertexTarget.holeIndex, 1);
                                }
                                this.hoveredVertexTarget = null;
                                this.core.saveAnnotations();
                                this.core.render();
                                return;
                            }
                        } else if (this.hoveredVertexTarget.ring === 'outer' && selectedObj.polygon) {
                            if (this.deleteOuterVertex(selectedObj, this.hoveredVertexTarget.index)) {
                                this.hoveredVertexTarget = null;
                                this.core.saveAnnotations();
                            }
                            this.core.render();
                            return;
                        }
                    }
                }
                if (this.core.selectedObjectId) {
                    const idx = this.core.annotations.objects.findIndex(o => o.id === this.core.selectedObjectId);
                    if (idx >= 0) {
                        this.core.annotations.objects.splice(idx, 1);
                        this.core.selectedObjectId = null;
                        this.hoveredVertexTarget = null;
                        this.core.saveAnnotations();
                        this.core.render();
                    }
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

    setCursor(cursor) {
        if (this.core && this.core.canvas) this.core.canvas.style.cursor = cursor;
    }

    toast(message, ms) {
        if (typeof window.showToast === 'function') window.showToast(message, ms || 2500);
    }

    // If the sidebar selection moved away from the add-hole target, the
    // pending hole no longer belongs to the selected polygon: cancel it
    // instead of silently attaching the hole to the old target.
    checkHoleTargetSelection(selectedId) {
        if (this.activeTool === 'add_hole' && this.holeTargetId &&
            selectedId !== this.holeTargetId) {
            this.activeTool = 'manual';
            this.holeTargetId = null;
            this.currentHolePoints = [];
            this.updateToolUI();
            this.toast('Add-hole cancelled: selection changed to another object.', 2500);
            return false;
        }
        return true;
    }

    // Sync the points mirror from the canonical polygon ring only when
    // it actually is a mirror (same length). A longer/different points
    // ring is data, not a mirror, and must never be overwritten by a
    // rollback or drag sync.
    syncPointsMirror(obj) {
        if (obj && Array.isArray(obj.points) && Array.isArray(obj.polygon) &&
            obj.points.length === obj.polygon.length) {
            obj.points = obj.polygon.map(q => [q[0], q[1]]);
        }
    }

    // Delete one outer-ring vertex only if the remaining ring stays
    // legal (validateOuterRing: area, self-intersection, holes still
    // fitting). The candidate is checked before mutating, so an illegal
    // deletion is a rollback by construction — nothing changes, nothing
    // is saved. A points ring that mirrored the polygon before the
    // deletion is re-mirrored after it (syncPointsMirror alone cannot:
    // the lengths differ by one once spliced); a non-mirror points ring
    // is data and is left alone.
    deleteOuterVertex(obj, index) {
        if (!obj || !Array.isArray(obj.polygon) || obj.polygon.length <= 3 ||
            !Number.isInteger(index) || index < 0 || index >= obj.polygon.length) {
            return false;
        }
        const candidate = obj.polygon.filter((_, i) => i !== index);
        const result = this.validateOuterRing({ polygon: candidate, holes: obj.holes || [] });
        if (!result.ok) {
            this.toast(`Vertex deletion rejected: ${result.reason}`, 3000);
            return false;
        }
        const wasMirror = Array.isArray(obj.points) &&
            obj.points.length === obj.polygon.length;
        obj.polygon.splice(index, 1);
        if (wasMirror) obj.points = obj.polygon.map(q => [q[0], q[1]]);
        this.invalidateBBoxCache(obj);
        return true;
    }

    // Insert a vertex at the edge midpoint nearest the pointer
    // (outer ring or a hole ring of the selected polygon). The
    // candidate ring is validated before anything mutates.
    insertVertexAtMidpoint(pt) {
        const obj = (this.core.annotations.objects || [])
            .find(o => o.id === this.core.selectedObjectId);
        if (!obj || obj.type !== 'polygon' || !obj.polygon || obj.polygon.length < 3) return false;
        const radius = this.px(12);
        let best = null;
        const scan = (ring, holeIndex) => {
            for (let i = 0; i < ring.length; i++) {
                const a = ring[i], b = ring[(i + 1) % ring.length];
                const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
                const d = Math.hypot(pt.x - mid[0], pt.y - mid[1]);
                if (d <= radius && (!best || d < best.d)) {
                    best = { d, holeIndex, afterIndex: i, mid };
                }
            }
        };
        scan(obj.polygon, -1);
        (obj.holes || []).forEach((hole, h) => {
            if (hole && hole.length >= 3) scan(hole, h);
        });
        if (!best) return false;
        if (best.holeIndex >= 0) {
            const hole = obj.holes[best.holeIndex];
            const candidate = hole.slice();
            candidate.splice(best.afterIndex + 1, 0, best.mid);
            const result = this.validateHole(candidate, obj, 0, 0, best.holeIndex);
            if (!result.ok) {
                this.toast(`Vertex insertion rejected: ${result.reason}`, 3000);
                return false;
            }
            obj.holes[best.holeIndex] = result.points;
        } else {
            const candidate = obj.polygon.slice();
            candidate.splice(best.afterIndex + 1, 0, best.mid);
            const result = this.validateOuterRing({ polygon: candidate, holes: obj.holes || [] });
            if (!result.ok) {
                this.toast(`Vertex insertion rejected: ${result.reason}`, 3000);
                return false;
            }
            const wasMirror = Array.isArray(obj.points) &&
                obj.points.length === obj.polygon.length;
            obj.polygon = candidate;
            if (wasMirror) obj.points = candidate.map(q => [q[0], q[1]]);
        }
        this.invalidateBBoxCache(obj);
        this.core.saveAnnotations();
        this.core.render();
        return true;
    }

    invalidateBBoxCache(obj) {
        if (obj) this._bboxCache.delete(obj);
    }

    // Cached polygon bbox for hover coarse-filtering: keyed by object
    // identity, validated by ring reference + length. In-place vertex
    // edits invalidate explicitly on drag end / cancel.
    polygonBBox(obj) {
        if (!obj || !Array.isArray(obj.polygon) || !obj.polygon.length) return null;
        const holesLen = Array.isArray(obj.holes)
            ? obj.holes.reduce((sum, h) => sum + (Array.isArray(h) ? h.length : 0), 0) : -1;
        const cached = this._bboxCache.get(obj);
        if (cached && cached.polygon === obj.polygon && cached.len === obj.polygon.length &&
            cached.holes === obj.holes && cached.holesLen === holesLen) {
            return cached.bbox;
        }
        // Include holes so the coarse bbox is a superset for both the
        // body hit test and the selected-vertex scan.
        let bbox = this.ringBBox(obj.polygon);
        (obj.holes || []).forEach(hole => {
            if (!hole || hole.length < 3) return;
            const hb = this.ringBBox(hole);
            if (hb && bbox) {
                bbox = [Math.min(bbox[0], hb[0]), Math.min(bbox[1], hb[1]),
                        Math.max(bbox[2], hb[2]), Math.max(bbox[3], hb[3])];
            }
        });
        this._bboxCache.set(obj, {
            polygon: obj.polygon, len: obj.polygon.length,
            holes: obj.holes, holesLen, bbox
        });
        return bbox;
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
        this.hoveredPolygonId = null;
        this.hoveredVertexIndex = null;
        this.hoveredVertexTarget = null;
        this.hoveredVertexPoint = null;
    }

    cancelCurrent() {
        // Roll back an in-progress vertex / polygon drag; discard strokes
        // and in-progress rings. Nothing half-finished is saved.
        if (this.draggedVertexTarget && this.draggedVertexSnapshot) {
            const snap = this.draggedVertexSnapshot;
            const obj = (this.core.annotations.objects || []).find(o => o.id === snap.objId);
            if (obj) {
                if (snap.ring === 'hole' && obj.holes && obj.holes[snap.holeIndex]) {
                    obj.holes[snap.holeIndex][snap.index] = [snap.point[0], snap.point[1]];
                } else if (snap.ring === 'outer' && obj.polygon) {
                    obj.polygon[snap.index] = [snap.point[0], snap.point[1]];
                    this.syncPointsMirror(obj);
                }
                this.invalidateBBoxCache(obj);
            }
        }
        if (this.isDraggingPolygon && this.polygonInitialVertices) {
            const obj = (this.core.annotations.objects || [])
                .find(o => o.id === (this.polygonDragObjectId || this.core.selectedObjectId));
            if (obj && obj.polygon) {
                obj.polygon = this.polygonInitialVertices.map(q => [q[0], q[1]]);
                if (this.polygonInitialHoles) {
                    obj.holes = this.polygonInitialHoles.map(h => h.map(q => [q[0], q[1]]));
                }
                this.syncPointsMirror(obj);
                this.invalidateBBoxCache(obj);
            }
        }
        this.holeTargetId = null;
        this.currentHolePoints = [];
        this.currentPolygonPoints = [];
        this.hoveredPolygonId = null;
        this.hoveredVertexIndex = null;
        this.hoveredVertexTarget = null;
        this.hoveredVertexPoint = null;
        this.draggedVertexIndex = null;
        this.draggedVertexTarget = null;
        this.draggedVertexSnapshot = null;
        this.draggedVertexStartPt = null;
        this.draggedVertexMoved = false;
        this.polygonDragMoved = false;
        this.isDraggingPolygon = false;
        this.polygonDragStartPoint = null;
        this.polygonInitialVertices = null;
        this.polygonInitialHoles = null;
        this.polygonDragObjectId = null;
        this.paintTargetId = null;
        this.isPainting = false;
        this.brushStrokePoints = [];
        if (this.activeTool === 'add_hole') this.activeTool = 'manual';
        this.updateToolUI();
        if (this.core) this.core.render();
    }

    // Nearest vertex (outer or hole) of the selected polygon within radius.
    nearestSelectedVertex(pt) {
        if (!this.core.selectedObjectId) return null;
        const obj = (this.core.annotations.objects || []).find(o => o.id === this.core.selectedObjectId);
        if (!obj || !obj.polygon) return null;
        const radius = this.px(10);
        // Bbox coarse reject: far from the selected polygon (and its
        // holes, which live inside it) no vertex can be within radius.
        const bb = this.polygonBBox(obj);
        if (bb && (pt.x < bb[0] - radius || pt.x > bb[2] + radius ||
                   pt.y < bb[1] - radius || pt.y > bb[3] + radius)) {
            return null;
        }
        let best = null, bestD2 = radius * radius;
        const scan = (ring, make) => {
            for (let i = 0; i < ring.length; i++) {
                const dx = pt.x - ring[i][0], dy = pt.y - ring[i][1];
                const d2 = dx * dx + dy * dy;
                if (d2 <= bestD2) { bestD2 = d2; best = make(i); }
            }
        };
        scan(obj.polygon, i => ({ ring: 'outer', index: i }));
        (obj.holes || []).forEach((hole, h) => {
            if (hole && hole.length >= 3) scan(hole, i => ({ ring: 'hole', holeIndex: h, index: i }));
        });
        return best;
    }

    // Idle-hover state from the pointer; returns whether it changed.
    updateHover(pt) {
        const prevVertex = this.hoveredVertexTarget;
        const prevPolygon = this.hoveredPolygonId;
        const prevPoint = this.hoveredVertexPoint;
        this.hoveredVertexTarget = this.nearestSelectedVertex(pt);
        this.hoveredPolygonId = null;
        const objects = this.sortedDescCached();
        let hoverObj = null;
        for (const obj of objects) {
            if (obj.type !== 'polygon' || !obj.polygon || obj.polygon.length < 3) continue;
            // Bbox coarse filter first: the point-in-polygon scan over a
            // many-vertex ring only runs for bbox-containing candidates.
            const bb = this.polygonBBox(obj);
            if (bb && (pt.x < bb[0] || pt.x > bb[2] || pt.y < bb[1] || pt.y > bb[3])) continue;
            if (this.isPointInHollowPolygon([pt.x, pt.y], obj.polygon, obj.holes)) {
                this.hoveredPolygonId = obj.id;
                hoverObj = obj;
                break;
            }
        }
        this.hoveredVertexPoint = null;
        if (hoverObj && hoverObj.id !== this.core.selectedObjectId) {
            const radius = this.px(10);
            let bestD2 = radius * radius;
            for (let i = 0; i < hoverObj.polygon.length; i++) {
                const v = hoverObj.polygon[i];
                const d2 = (pt.x - v[0]) ** 2 + (pt.y - v[1]) ** 2;
                if (d2 <= bestD2) {
                    bestD2 = d2;
                    this.hoveredVertexPoint = { objId: hoverObj.id, x: v[0], y: v[1], index: i };
                }
            }
        }
        const vertexChanged = JSON.stringify(prevVertex) !== JSON.stringify(this.hoveredVertexTarget);
        const pointChanged = JSON.stringify(prevPoint) !== JSON.stringify(this.hoveredVertexPoint);
        return vertexChanged || pointChanged || prevPolygon !== this.hoveredPolygonId;
    }

    refreshCursor(pt) {
        if (this.activeTool === 'brush' || this.activeTool === 'eraser') {
            this.setCursor('none');
            return;
        }
        if (!pt || this.activeTool === 'add_hole' ||
            this.currentPolygonPoints.length > 0 || this.currentHolePoints.length > 0) {
            this.setCursor('crosshair');
            return;
        }
        this.updateHover(pt);
        this.setCursor(this.hoveredVertexTarget || this.hoveredVertexPoint
            ? 'crosshair'
            : (this.hoveredPolygonId ? 'move' : 'crosshair'));
    }

    updateToolUI() {
        this.setCursor((this.activeTool === 'brush' || this.activeTool === 'eraser') ? 'none' : 'crosshair');
        $('#btn-brush-tool').toggleClass('active btn-info text-white', this.activeTool === 'brush');
        $('#btn-eraser-tool').toggleClass('active btn-danger text-white', this.activeTool === 'eraser');
        $('#btn-add-hole').toggleClass('active btn-warning text-dark', this.activeTool === 'add_hole');
        if (this.activeTool === 'brush' || this.activeTool === 'eraser') {
            $('#brush-size-controls').show();
        } else {
            $('#brush-size-controls').hide();
        }
    }

    getSelectedClass() {
        if (this.core.selectedClass) return this.core.selectedClass;
        if (typeof window.activeClass !== 'undefined' && window.activeClass) return window.activeClass;
        const activeLi = $('#class-list li.active');
        if (activeLi.length) {
            const cls = activeLi.data('class-name');
            if (cls) {
                this.core.selectedClass = cls;
                return cls;
            }
        }
        return null;
    }

    onMouseDown(pt, e) {
        if (e.button === 1 || this.core.isSpacePressed) return;

        if (this.activeTool === 'add_hole') {
            if (!this.checkHoleTargetSelection(this.core.selectedObjectId)) {
                this.core.render();
                return;
            }
            const targetId = this.holeTargetId || this.core.selectedObjectId;
            const selectedObj = this.core.annotations.objects ? this.core.annotations.objects.find(o => o.id === targetId) : null;
            if (!selectedObj || selectedObj.type !== 'polygon') {
                this.activeTool = 'manual';
                this.holeTargetId = null;
                this.currentHolePoints = [];
                this.updateToolUI();
                return;
            }
            this.holeTargetId = selectedObj.id;
            this.setCursor('crosshair');
            if (e.detail === 2) {
                this.closeHole();
                return;
            }
            if (this.currentHolePoints.length > 0) {
                const startPt = this.currentHolePoints[0];
                const distToStart = Math.hypot(pt.x - startPt[0], pt.y - startPt[1]);
                const snapRadius = this.px(12);

                if (this.currentHolePoints.length >= 3 && distToStart <= snapRadius) {
                    this.closeHole();
                    return;
                }
            }
            this.currentHolePoints.push([pt.x, pt.y]);
            this.core.render();
            return;
        }

        if (this.activeTool === 'brush' || this.activeTool === 'eraser') {
            this.setCursor('none');
            if (this.activeTool === 'eraser') {
                // Topmost (highest z_order) polygon under the eraser wins.
                let targetObj = null;
                const objects = this.core.getSortedObjects().slice().reverse();
                const r = this.px(this.brushRadius);
                for (let obj of objects) {
                    if (obj.type !== 'polygon' || !obj.polygon || obj.polygon.length < 3) continue;
                    if (this.isPointInHollowPolygon([pt.x, pt.y], obj.polygon, obj.holes)) {
                        targetObj = obj;
                        break;
                    }
                    const rings = [obj.polygon].concat((obj.holes || []).filter(h => h && h.length >= 3));
                    let nearEdge = false;
                    for (let ring of rings) {
                        for (let k = 0; k < ring.length; k++) {
                            if (this.pointSegmentDistance([pt.x, pt.y], ring[k], ring[(k + 1) % ring.length]) <= r) {
                                nearEdge = true;
                                break;
                            }
                        }
                        if (nearEdge) break;
                    }
                    if (nearEdge) { targetObj = obj; break; }
                }
                if (!targetObj) {
                    // Eraser starting on empty space is a no-op: do not enter
                    // painting and do not disturb the current selection.
                    return;
                }
                this.paintTargetId = targetObj.id;
                this.core.selectedObjectId = targetObj.id;
                this.core.updateSidebarList();
            } else {
                const selectedObj = (this.core.annotations.objects || [])
                    .find(o => o.id === this.core.selectedObjectId);
                const growTarget = (selectedObj && selectedObj.type === 'polygon' &&
                    Array.isArray(selectedObj.polygon) &&
                    selectedObj.polygon.length >= 3) ? selectedObj : null;
                // Growing an existing polygon inherits its label; a
                // class is only required to create a new polygon.
                if (!growTarget && !this.getSelectedClass()) {
                    this.toast("Please select a Class from the right sidebar first!", 3000);
                    return;
                }
                this.paintTargetId = growTarget ? growTarget.id : null;
            }
            this.isPainting = true;
            this.brushStrokePoints = [[pt.x, pt.y]];
            this.core.render();
            return;
        }

        if (e.detail === 2) {
            if (this.currentPolygonPoints.length >= 3) {
                this.closePolygon();
            } else if (this.currentPolygonPoints.length <= 1) {
                // Double-click an edge midpoint of the selected polygon
                // to insert a vertex there. A 1-point buffer is just
                // the first click of this double-click.
                if (this.insertVertexAtMidpoint(pt)) {
                    this.currentPolygonPoints = [];
                    this.core.render();
                }
            }
            return;
        }

        if (this.currentPolygonPoints.length > 0) {
            const startPt = this.currentPolygonPoints[0];
            const distToStart = Math.hypot(pt.x - startPt[0], pt.y - startPt[1]);
            const snapRadius = this.px(12);

            if (this.currentPolygonPoints.length >= 3 && distToStart <= snapRadius) {
                this.closePolygon();
                return;
            }

            this.currentPolygonPoints.push([pt.x, pt.y]);
            this.core.render();
            return;
        }

        if (this.core.selectedObjectId) {
            const target = this.nearestSelectedVertex(pt);
            if (target) {
                const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
                const ring = target.ring === 'hole'
                    ? selectedObj.holes[target.holeIndex] : selectedObj.polygon;
                this.draggedVertexTarget = target;
                this.draggedVertexSnapshot = {
                    objId: selectedObj.id, ring: target.ring,
                    holeIndex: target.holeIndex, index: target.index,
                    point: [ring[target.index][0], ring[target.index][1]]
                };
                this.draggedVertexStartPt = { x: pt.x, y: pt.y };
                this.draggedVertexMoved = false;
                this.setCursor('grabbing');
                return;
            }
        }

        const objects = this.core.getSortedObjects().slice().reverse();
        for (let obj of objects) {
            if (obj.type === 'polygon' && obj.polygon) {
                if (this.isPointInHollowPolygon([pt.x, pt.y], obj.polygon, obj.holes)) {
                    this.core.selectedObjectId = obj.id;
                    this.isDraggingPolygon = true;
                    this.polygonDragMoved = false;
                    this.polygonDragObjectId = obj.id;
                    this.polygonDragStartPoint = { x: pt.x, y: pt.y };
                    this.polygonInitialVertices = obj.polygon.map(v => [v[0], v[1]]);
                    this.polygonInitialHoles = (obj.holes || []).map(h => h.map(v => [v[0], v[1]]));
                    this.setCursor('grabbing');
                    this.core.updateSidebarList();
                    this.core.render();
                    return;
                }
            }
        }

        const currentClass = this.getSelectedClass();
        if (!currentClass) {
            if (typeof window.showToast === 'function') {
                window.showToast("Please select a Class from the right sidebar first!", 3000);
            } else {
                window.sysAlert("Please select a Class from the right sidebar first!", "warning");
            }
            return;
        }

        this.core.selectedObjectId = null;
        this.core.updateSidebarList();
        this.setCursor('crosshair');
        this.currentPolygonPoints = [[pt.x, pt.y]];
        this.core.render();
    }

    onMouseMove(pt, e) {
        this.hoverPoint = pt;

        if (this.isPainting) {
            this.brushStrokePoints.push([pt.x, pt.y]);
            this.setCursor('none');
            this.core.render();
            return;
        }

        if (this.draggedVertexTarget !== null && this.core.selectedObjectId) {
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj && this.draggedVertexStartPt &&
                Math.hypot(pt.x - this.draggedVertexStartPt.x,
                           pt.y - this.draggedVertexStartPt.y) <= 0.5) {
                // Within the moved threshold the vertex must not snap to
                // the pointer; restore it if an earlier move applied.
                if (this.draggedVertexMoved && this.draggedVertexSnapshot) {
                    const snap = this.draggedVertexSnapshot;
                    const ring = snap.ring === 'hole'
                        ? (selectedObj.holes || [])[snap.holeIndex] : selectedObj.polygon;
                    if (ring) ring[snap.index] = [snap.point[0], snap.point[1]];
                    this.invalidateBBoxCache(selectedObj);
                    this.core.render();
                }
                return;
            }
            if (selectedObj) {
                this.draggedVertexMoved = true;
                if (this.draggedVertexTarget.ring === 'outer' && selectedObj.polygon) {
                    selectedObj.polygon[this.draggedVertexTarget.index] = [pt.x, pt.y];
                    this.setCursor('grabbing');
                    this.core.render();
                    return;
                } else if (this.draggedVertexTarget.ring === 'hole' && selectedObj.holes) {
                    const hole = selectedObj.holes[this.draggedVertexTarget.holeIndex];
                    if (hole) {
                        hole[this.draggedVertexTarget.index] = [pt.x, pt.y];
                        this.setCursor('grabbing');
                        this.core.render();
                        return;
                    }
                }
            }
        }

        if (this.isDraggingPolygon && this.core.selectedObjectId && this.polygonDragStartPoint && this.polygonInitialVertices) {
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj && selectedObj.polygon) {
                const dx = pt.x - this.polygonDragStartPoint.x;
                const dy = pt.y - this.polygonDragStartPoint.y;
                if (Math.hypot(dx, dy) <= 0.5) {
                    // Within the moved threshold geometry must not change;
                    // restore the initial rings if an earlier move applied.
                    if (this.polygonDragMoved) {
                        selectedObj.polygon = this.polygonInitialVertices.map(q => [q[0], q[1]]);
                        if (this.polygonInitialHoles) {
                            selectedObj.holes = this.polygonInitialHoles.map(h => h.map(q => [q[0], q[1]]));
                        }
                        this.syncPointsMirror(selectedObj);
                        this.invalidateBBoxCache(selectedObj);
                        this.core.render();
                    }
                    return;
                }
                this.polygonDragMoved = true;
                for (let i = 0; i < selectedObj.polygon.length; i++) {
                    selectedObj.polygon[i] = [
                        this.polygonInitialVertices[i][0] + dx,
                        this.polygonInitialVertices[i][1] + dy
                    ];
                }
                if (selectedObj.holes && this.polygonInitialHoles) {
                    for (let h = 0; h < selectedObj.holes.length; h++) {
                        if (this.polygonInitialHoles[h]) {
                            for (let i = 0; i < selectedObj.holes[h].length; i++) {
                                selectedObj.holes[h][i] = [
                                    this.polygonInitialHoles[h][i][0] + dx,
                                    this.polygonInitialHoles[h][i][1] + dy
                                ];
                            }
                        }
                    }
                }
                this.syncPointsMirror(selectedObj);
                this.setCursor('grabbing');
                this.core.render();
                return;
            }
        }

        if (this.activeTool === 'brush' || this.activeTool === 'eraser') {
            // Brush ring follows the pointer; render directly.
            this.hoveredPolygonId = null;
            this.hoveredVertexTarget = null;
            this.setCursor('none');
            this.core.render();
            return;
        }

        if (this.currentPolygonPoints.length > 0 || this.currentHolePoints.length > 0 || this.activeTool === 'add_hole') {
            this.hoveredPolygonId = null;
            this.setCursor('crosshair');
            this.core.render();
            return;
        }

        // Idle hover: nearest vertex of the selected polygon, then the
        // topmost polygon body (reverse z_order). Render only on change.
        const changed = this.updateHover(pt);
        this.setCursor(this.hoveredVertexTarget || this.hoveredVertexPoint
            ? 'crosshair'
            : (this.hoveredPolygonId ? 'move' : 'crosshair'));
        if (changed) this.core.render();
    }

    onMouseUp(pt, e) {
        if (this.isPainting) {
            this.isPainting = false;
            const changed = this.finishBrushStroke();
            this.brushStrokePoints = [];
            this.paintTargetId = null;
            this.refreshCursor(pt);
            if (changed) {
                this.core.saveAnnotations();
                this.core.updateSidebarList();
            }
            this.core.render();
            return;
        }

        if (this.draggedVertexTarget !== null) {
            const target = this.draggedVertexTarget;
            const snap = this.draggedVertexSnapshot;
            const moved = this.draggedVertexMoved;
            this.draggedVertexTarget = null;
            this.draggedVertexSnapshot = null;
            this.draggedVertexStartPt = null;
            this.draggedVertexMoved = false;
            const obj = (this.core.annotations.objects || [])
                .find(o => o.id === (snap ? snap.objId : this.core.selectedObjectId));
            if (moved) {
                let result = { ok: true, reason: '' };
                if (obj && target.ring === 'hole' && obj.holes && obj.holes[target.holeIndex]) {
                    result = this.validateHole(obj.holes[target.holeIndex], obj, 0, 0, target.holeIndex);
                } else if (obj && target.ring === 'outer') {
                    // Outer ring must stay legal (self-intersection, area,
                    // holes still fitting) even when there are no holes.
                    result = this.validateOuterRing(obj);
                }
                if (!result.ok && obj && snap) {
                    const ring = snap.ring === 'hole' ? obj.holes[snap.holeIndex] : obj.polygon;
                    if (ring) ring[snap.index] = [snap.point[0], snap.point[1]];
                    this.syncPointsMirror(obj);
                    this.toast(`Vertex edit rejected: ${result.reason}`, 3000);
                } else {
                    if (obj) this.syncPointsMirror(obj);
                    this.core.saveAnnotations();
                }
                if (obj) this.invalidateBBoxCache(obj);
            }
            // No move: plain click on a vertex — nothing changed, no save.
            this.refreshCursor(pt);
            this.core.render();
        }

        if (this.isDraggingPolygon) {
            const moved = this.polygonDragMoved;
            const dragObj = (this.core.annotations.objects || [])
                .find(o => o.id === this.polygonDragObjectId);
            this.isDraggingPolygon = false;
            this.polygonDragMoved = false;
            this.polygonDragStartPoint = null;
            this.polygonInitialVertices = null;
            this.polygonInitialHoles = null;
            this.polygonDragObjectId = null;
            if (dragObj) this.invalidateBBoxCache(dragObj);
            this.refreshCursor(pt);
            // No move: plain click selecting the polygon — no save.
            if (moved) this.core.saveAnnotations();
            this.core.render();
        }
    }

    pointSegmentDistance(point, a, b) {
        const dx = b[0] - a[0], dy = b[1] - a[1];
        const len2 = dx * dx + dy * dy;
        let t = len2 ? ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / len2 : 0;
        t = Math.max(0, Math.min(1, t));
        return Math.hypot(point[0] - (a[0] + t * dx), point[1] - (a[1] + t * dy));
    }

    segmentsIntersect(a, b, c, d) {
        const orient = (p, q, r) => {
            const v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
            if (Math.abs(v) < 1e-9) return 0;
            return v > 0 ? 1 : -1;
        };
        const onSegment = (p, q, r) =>
            q[0] >= Math.min(p[0], r[0]) - 1e-9 && q[0] <= Math.max(p[0], r[0]) + 1e-9 &&
            q[1] >= Math.min(p[1], r[1]) - 1e-9 && q[1] <= Math.max(p[1], r[1]) + 1e-9;
        const o1 = orient(a, b, c), o2 = orient(a, b, d);
        const o3 = orient(c, d, a), o4 = orient(c, d, b);
        if (o1 !== o2 && o3 !== o4) return true;
        if (o1 === 0 && onSegment(a, c, b)) return true;
        if (o2 === 0 && onSegment(a, d, b)) return true;
        if (o3 === 0 && onSegment(c, a, d)) return true;
        if (o4 === 0 && onSegment(c, b, d)) return true;
        return false;
    }

    segmentSegmentDistance(a, b, c, d) {
        if (this.segmentsIntersect(a, b, c, d)) return 0;
        return Math.min(
            this.pointSegmentDistance(a, c, d), this.pointSegmentDistance(b, c, d),
            this.pointSegmentDistance(c, a, b), this.pointSegmentDistance(d, a, b));
    }

    // Does the brush disc swept along the stroke touch the polygon region?
    strokeIntersectsPolygon(strokePoints, radius, obj) {
        if (!obj || !obj.polygon || obj.polygon.length < 3 || !strokePoints.length) return false;
        // Coarse bbox reject first.
        let sMinX = Infinity, sMinY = Infinity, sMaxX = -Infinity, sMaxY = -Infinity;
        for (const p of strokePoints) {
            if (p[0] < sMinX) sMinX = p[0];
            if (p[1] < sMinY) sMinY = p[1];
            if (p[0] > sMaxX) sMaxX = p[0];
            if (p[1] > sMaxY) sMaxY = p[1];
        }
        let pMinX = Infinity, pMinY = Infinity, pMaxX = -Infinity, pMaxY = -Infinity;
        for (const p of obj.polygon) {
            if (p[0] < pMinX) pMinX = p[0];
            if (p[1] < pMinY) pMinY = p[1];
            if (p[0] > pMaxX) pMaxX = p[0];
            if (p[1] > pMaxY) pMaxY = p[1];
        }
        if (sMaxX + radius < pMinX || sMinX - radius > pMaxX ||
            sMaxY + radius < pMinY || sMinY - radius > pMaxY) return false;
        // Decimate the stroke for the point-in-polygon sweep. The exact
        // segment/edge distance test below still runs on the original
        // segments (bbox-filtered), so decimation cannot widen the disc.
        const step = Math.max(0.5, radius * 0.5);
        const kept = [strokePoints[0]];
        for (let i = 1; i < strokePoints.length; i++) {
            const last = kept[kept.length - 1];
            if (Math.hypot(strokePoints[i][0] - last[0], strokePoints[i][1] - last[1]) >= step) {
                kept.push(strokePoints[i]);
            }
        }
        const tail = strokePoints[strokePoints.length - 1];
        if (kept[kept.length - 1] !== tail) kept.push(tail);
        for (const p of kept) {
            if (this.isPointInHollowPolygon(p, obj.polygon, obj.holes)) return true;
        }
        const rings = [obj.polygon].concat((obj.holes || []).filter(h => h && h.length >= 3));
        const segments = [];
        if (strokePoints.length === 1) segments.push([strokePoints[0], strokePoints[0]]);
        for (let i = 1; i < strokePoints.length; i++) {
            const a = strokePoints[i - 1], b = strokePoints[i];
            if (Math.max(a[0], b[0]) < pMinX - radius || Math.min(a[0], b[0]) > pMaxX + radius ||
                Math.max(a[1], b[1]) < pMinY - radius || Math.min(a[1], b[1]) > pMaxY + radius) continue;
            segments.push([a, b]);
        }
        const reach = radius;
        for (const ring of rings) {
            for (let k = 0; k < ring.length; k++) {
                const e0 = ring[k], e1 = ring[(k + 1) % ring.length];
                const eMinX = Math.min(e0[0], e1[0]) - reach, eMaxX = Math.max(e0[0], e1[0]) + reach;
                const eMinY = Math.min(e0[1], e1[1]) - reach, eMaxY = Math.max(e0[1], e1[1]) + reach;
                if (sMaxX < eMinX || sMinX > eMaxX || sMaxY < eMinY || sMinY > eMaxY) continue;
                for (const seg of segments) {
                    if (Math.max(seg[0][0], seg[1][0]) < eMinX || Math.min(seg[0][0], seg[1][0]) > eMaxX ||
                        Math.max(seg[0][1], seg[1][1]) < eMinY || Math.min(seg[0][1], seg[1][1]) > eMaxY) continue;
                    if (this.segmentSegmentDistance(seg[0], seg[1], e0, e1) <= reach) return true;
                }
            }
        }
        return false;
    }

    makeComponentObject(component, sourceObj, label, seq) {
        // A split-off component inherits only whitelisted metadata from
        // the source (attributes/occluded/group/source/score/outside):
        // stale geometry fields (keypoints/obb/angle_deg/ellipse/cuboid/
        // area/...) must never ride along onto the new polygon.
        // Attributes are duplicated (e.g. ocr_text appears on both
        // pieces) — that is the split semantics: each piece keeps the
        // source's data until edited. track_id is cleared so pieces are
        // not one track.
        const obj = {};
        if (sourceObj) {
            const METADATA_FIELDS = ['group', 'group_id', 'source', 'score',
                                     'outside', 'frame_attributes'];
            for (const field of METADATA_FIELDS) {
                if (sourceObj[field] !== undefined) {
                    obj[field] = JSON.parse(JSON.stringify(sourceObj[field]));
                }
            }
        }
        obj.id = 'poly_' + Date.now() + '_' + seq + '_' + Math.random().toString(36).slice(2, 7);
        obj.type = 'polygon';
        obj.label = sourceObj ? sourceObj.label : label;
        obj.polygon = component.boundary;
        obj.points = component.boundary.map(q => [q[0], q[1]]);
        obj.holes = component.holes;
        obj.attributes = sourceObj && sourceObj.attributes
            ? JSON.parse(JSON.stringify(sourceObj.attributes)) : {};
        obj.occluded = sourceObj ? Boolean(sourceObj.occluded) : false;
        // Effective z: an undefined z_order sorts as 0, so the new piece
        // stays on the source's layer instead of jumping to the front.
        obj.z_order = sourceObj
            ? ((sourceObj.z_order === undefined || sourceObj.z_order === null ||
                !Number.isFinite(Number(sourceObj.z_order))) ? 0 : Number(sourceObj.z_order))
            : (typeof this.core.nextZOrder === 'function' ? this.core.nextZOrder() : 0);
        if (sourceObj && sourceObj.track_id !== undefined) obj.track_id = null;
        // Bbox, when the source carried one, describes this piece.
        if (sourceObj && Array.isArray(sourceObj.bbox)) {
            const bb = this.ringBBox(component.boundary);
            if (bb) obj.bbox = bb;
        }
        return obj;
    }

    ringBBox(ring) {
        if (!ring || !ring.length) return null;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of ring) {
            if (p[0] < minX) minX = p[0];
            if (p[1] < minY) minY = p[1];
            if (p[0] > maxX) maxX = p[0];
            if (p[1] > maxY) maxY = p[1];
        }
        return [minX, minY, maxX, maxY];
    }

    // RDP with a floor: if simplification collapses a thin/small ring to
    // <3 points, fall back to the raw boundary, then to its bbox polygon,
    // so the component is never silently dropped.
    simplifyRingKeep(ring, epsilon) {
        const simplified = this.simplifyPolygonRDP(ring, epsilon);
        if (simplified.length >= 3) return simplified;
        if (ring.length >= 3) return ring.map(q => [q[0], q[1]]);
        const bb = this.ringBBox(ring);
        if (!bb) return simplified;
        const [x1, y1, x2, y2] = bb;
        // A 1-2px component becomes its pixel-cell rectangle.
        return [[x1, y1], [Math.max(x2, x1 + 1), y1],
                [Math.max(x2, x1 + 1), Math.max(y2, y1 + 1)], [x1, Math.max(y2, y1 + 1)]];
    }

    finishBrushStroke() {
        if (!this.brushStrokePoints || this.brushStrokePoints.length === 0) return false;
        if (!this.core.image) return false;

        const imgW = this.core.image.naturalWidth;
        const imgH = this.core.image.naturalHeight;
        if (!imgW || !imgH) return false;
        const currentClass = this.getSelectedClass();
        const r = this.px(this.brushRadius);
        const isEraser = this.activeTool === 'eraser';

        let target = null;
        const targetId = this.paintTargetId || this.core.selectedObjectId;
        if (targetId) {
            const found = this.core.annotations.objects.find(o => o.id === targetId);
            if (found && found.type === 'polygon' && found.polygon && found.polygon.length >= 3) target = found;
        }
        if (isEraser && !target) return false;

        // A brush stroke that never touches the selected polygon must not
        // merge into (and simplify/rewrite) it: it creates new object(s).
        // An eraser stroke with no intersection is a no-op.
        let mergeTarget = null;
        if (target && this.strokeIntersectsPolygon(this.brushStrokePoints, r, target)) {
            mergeTarget = target;
        } else if (isEraser) {
            return false;
        }
        // Brand-new brush objects need a real selected class (merging
        // into / splitting an existing polygon inherits its label):
        // never invent a ghost 'object' label.
        if (!mergeTarget && !currentClass) {
            this.toast('Please select a Class from the right sidebar first!', 3000);
            return false;
        }

        let minX = imgW, minY = imgH, maxX = 0, maxY = 0;
        for (let p of this.brushStrokePoints) {
            minX = Math.min(minX, Math.floor(p[0] - r - 5));
            minY = Math.min(minY, Math.floor(p[1] - r - 5));
            maxX = Math.max(maxX, Math.ceil(p[0] + r + 5));
            maxY = Math.max(maxY, Math.ceil(p[1] + r + 5));
        }
        if (mergeTarget) {
            for (let p of mergeTarget.polygon) {
                minX = Math.min(minX, Math.floor(p[0] - 5));
                minY = Math.min(minY, Math.floor(p[1] - 5));
                maxX = Math.max(maxX, Math.ceil(p[0] + 5));
                maxY = Math.max(maxY, Math.ceil(p[1] + 5));
            }
        }
        minX = Math.max(0, minX); minY = Math.max(0, minY);
        maxX = Math.min(imgW - 1, maxX); maxY = Math.min(imgH - 1, maxY);
        if (maxX < minX || maxY < minY) {
            if (!isEraser) this.toast('Brush stroke was outside the image; nothing was created.', 2500);
            return false;
        }
        const regionW = maxX - minX + 1;
        const regionH = maxY - minY + 1;

        const drawPolygonMask = (ctx, obj) => {
            ctx.beginPath();
            ctx.moveTo(obj.polygon[0][0], obj.polygon[0][1]);
            for (let i = 1; i < obj.polygon.length; i++) ctx.lineTo(obj.polygon[i][0], obj.polygon[i][1]);
            ctx.closePath();
            (obj.holes || []).forEach(hole => {
                if (!hole || hole.length < 3) return;
                ctx.moveTo(hole[0][0], hole[0][1]);
                for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                ctx.closePath();
            });
            ctx.fillStyle = '#ffffff';
            ctx.fill('evenodd');
        };

        // Rasterize only the affected region, not two full-image canvases.
        const offCanvas = document.createElement('canvas');
        offCanvas.width = regionW;
        offCanvas.height = regionH;
        const ctx = offCanvas.getContext('2d');
        ctx.translate(-minX, -minY);

        let overlapCtx = null;
        if (mergeTarget) {
            const overlapCanvas = document.createElement('canvas');
            overlapCanvas.width = regionW;
            overlapCanvas.height = regionH;
            overlapCtx = overlapCanvas.getContext('2d');
            overlapCtx.translate(-minX, -minY);
            drawPolygonMask(overlapCtx, mergeTarget);
            drawPolygonMask(ctx, mergeTarget);
        }

        ctx.save();
        if (isEraser) {
            ctx.globalCompositeOperation = 'destination-out';
            ctx.fillStyle = '#000000';
            ctx.strokeStyle = '#000000';
        } else {
            ctx.fillStyle = '#ffffff';
            ctx.strokeStyle = '#ffffff';
        }
        ctx.beginPath();
        for (let p of this.brushStrokePoints) {
            ctx.moveTo(p[0] + r, p[1]);
            ctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
        }
        ctx.fill();
        if (this.brushStrokePoints.length > 1) {
            ctx.lineWidth = r * 2;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.beginPath();
            ctx.moveTo(this.brushStrokePoints[0][0], this.brushStrokePoints[0][1]);
            for (let i = 1; i < this.brushStrokePoints.length; i++) {
                ctx.lineTo(this.brushStrokePoints[i][0], this.brushStrokePoints[i][1]);
            }
            ctx.stroke();
        }
        ctx.restore();

        const extracted = this.extractContoursAndHoles(ctx, minX, minY, maxX, maxY, imgW, imgH, overlapCtx);
        if (extracted === null) {
            // A contour failed to close: discard the whole stroke instead of
            // saving a truncated polygon.
            this.toast('Brush stroke could not be traced cleanly; nothing was changed.', 3000);
            return false;
        }

        const components = extracted.map(c => ({
            boundary: this.simplifyRingKeep(c.boundary, 1.8),
            holes: c.holes.map(h => this.simplifyRingKeep(h, 1.8)),
            area: c.area,
            overlap: c.overlap
        }));

        if (components.length === 0) {
            if (extracted.solidPixels > 0) {
                // Raster had pixels but no component survived tracing:
                // never delete the object or pretend the stroke worked.
                this.toast('Brush stroke left only untraceable pixels; nothing was changed.', 3000);
                return false;
            }
            if (isEraser && mergeTarget) {
                const idx = this.core.annotations.objects.findIndex(o => o.id === mergeTarget.id);
                if (idx >= 0) this.core.annotations.objects.splice(idx, 1);
                this.core.selectedObjectId = null;
                return true;
            }
            if (!isEraser) {
                this.toast('Brush stroke produced no pixels (too small or outside the image); nothing was created.', 3000);
            }
            return false;
        }

        if (mergeTarget) {
            // The component overlapping the original polygon most keeps the
            // original object (id / track_id); every other component becomes
            // a new polygon copying label/attributes/occluded/z_order.
            let keep = components[0];
            for (let c of components) {
                if (c.overlap > keep.overlap || (c.overlap === keep.overlap && c.area > keep.area)) keep = c;
            }
            // A points ring that was not an exact mirror of the old
            // polygon is separate data: paint must not overwrite it.
            const wasMirror = Array.isArray(mergeTarget.points) &&
                mergeTarget.points.length === mergeTarget.polygon.length &&
                mergeTarget.points.every((q, i) =>
                    Number(q[0]) === Number(mergeTarget.polygon[i][0]) &&
                    Number(q[1]) === Number(mergeTarget.polygon[i][1]));
            const origPoints = Array.isArray(mergeTarget.points)
                ? mergeTarget.points.map(q => [q[0], q[1]]) : null;
            mergeTarget.polygon = keep.boundary;
            mergeTarget.points = wasMirror
                ? keep.boundary.map(q => [q[0], q[1]])
                : origPoints;
            if (!wasMirror && !origPoints) delete mergeTarget.points;
            mergeTarget.holes = keep.holes;
            const keepBb = this.ringBBox(keep.boundary);
            if (keepBb && Array.isArray(mergeTarget.bbox)) mergeTarget.bbox = keepBb;
            let seq = 0;
            for (let c of components) {
                if (c === keep) continue;
                this.core.annotations.objects.push(this.makeComponentObject(c, mergeTarget, currentClass, seq++));
            }
            this.core.selectedObjectId = mergeTarget.id;
        } else {
            let largest = null;
            components.forEach((c, i) => {
                const obj = this.makeComponentObject(c, null, currentClass, i);
                this.core.annotations.objects.push(obj);
                if (!largest || c.area > largest.area) largest = { area: c.area, id: obj.id };
            });
            this.core.selectedObjectId = largest.id;
        }
        return true;
    }

    // Returns an array of connected components
    // [{boundary, holes, area, overlap}] (with .solidPixels attached), or
    // null when a contour cannot be traced to closure (caller must abandon
    // the write-back). Isolated 1-2px components and holes are brush
    // noise: they are discarded (and excluded from solidPixels) rather
    // than becoming objects/holes, and discarding them is not data loss.
    // Anything larger — including thin remnants with area > 2 — is kept.
    // ctx/overlapCtx are canvases cropped to [minX..maxX]x[minY..maxY]
    // (translated by -minX,-minY).
    extractContoursAndHoles(ctx, minX, minY, maxX, maxY, w, h, overlapCtx) {
        const regionW = maxX - minX + 1;
        const regionH = maxY - minY + 1;
        if (regionW <= 0 || regionH <= 0) {
            const empty = [];
            empty.solidPixels = 0;
            return empty;
        }
        const data = ctx.getImageData(0, 0, regionW, regionH).data;
        const overlapData = overlapCtx ? overlapCtx.getImageData(0, 0, regionW, regionH).data : null;
        const isSolid = (x, y) => {
            if (x < minX || y < minY || x > maxX || y > maxY) return false;
            return data[((y - minY) * regionW + (x - minX)) * 4 + 3] > 128;
        };
        const cellRect = (x1, y1, x2, y2) => [
            [x1, y1], [x2 + 1, y1], [x2 + 1, y2 + 1], [x1, y2 + 1]
        ];
        const solidLabel = new Int32Array(regionW * regionH).fill(-1);
        const emptyLabel = new Int32Array(regionW * regionH).fill(-1);
        const idxOf = (x, y) => (y - minY) * regionW + (x - minX);
        const inRegion = (x, y) => x >= minX && x <= maxX && y >= minY && y <= maxY;

        // Label solid components (8-connectivity, matching the tracer).
        const components = [];
        for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                if (!isSolid(x, y) || solidLabel[idxOf(x, y)] !== -1) continue;
                const id = components.length;
                const comp = { id, area: 0, overlap: 0, startX: x, startY: y, holes: [],
                               minX: x, minY: y, maxX: x, maxY: y };
                const stack = [[x, y]];
                solidLabel[idxOf(x, y)] = id;
                while (stack.length) {
                    const [cx, cy] = stack.pop();
                    comp.area++;
                    if (cx < comp.minX) comp.minX = cx;
                    if (cx > comp.maxX) comp.maxX = cx;
                    if (cy < comp.minY) comp.minY = cy;
                    if (cy > comp.maxY) comp.maxY = cy;
                    if (overlapData && overlapData[((cy - minY) * regionW + (cx - minX)) * 4 + 3] > 128) comp.overlap++;
                    if (cy < comp.startY || (cy === comp.startY && cx < comp.startX)) {
                        comp.startX = cx; comp.startY = cy;
                    }
                    for (let dy = -1; dy <= 1; dy++) {
                        for (let dx = -1; dx <= 1; dx++) {
                            if (!dx && !dy) continue;
                            const nx = cx + dx, ny = cy + dy;
                            if (!inRegion(nx, ny)) continue;
                            const nIdx = idxOf(nx, ny);
                            if (solidLabel[nIdx] === -1 && isSolid(nx, ny)) {
                                solidLabel[nIdx] = id;
                                stack.push([nx, ny]);
                            }
                        }
                    }
                }
                components.push(comp);
            }
        }
        const kept = components.filter(c => c.area > 2);
        if (kept.length === 0) {
            const empty = [];
            empty.solidPixels = 0;
            return empty;
        }

        // Exterior empty space floods in from the region border (4-connectivity).
        const floodEmpty = (sx, sy, label) => {
            const cells = { area: 0, startX: sx, startY: sy, adjacent: new Map(),
                            minX: sx, minY: sy, maxX: sx, maxY: sy };
            const stack = [[sx, sy]];
            emptyLabel[idxOf(sx, sy)] = label;
            while (stack.length) {
                const [cx, cy] = stack.pop();
                cells.area++;
                if (cx < cells.minX) cells.minX = cx;
                if (cx > cells.maxX) cells.maxX = cx;
                if (cy < cells.minY) cells.minY = cy;
                if (cy > cells.maxY) cells.maxY = cy;
                if (cy < cells.startY || (cy === cells.startY && cx < cells.startX)) {
                    cells.startX = cx; cells.startY = cy;
                }
                const neighbors = [[cx + 1, cy], [cx - 1, cy], [cx, cy + 1], [cx, cy - 1]];
                for (let [nx, ny] of neighbors) {
                    if (!inRegion(nx, ny)) continue;
                    if (isSolid(nx, ny)) {
                        const sid = solidLabel[idxOf(nx, ny)];
                        if (sid >= 0) cells.adjacent.set(sid, (cells.adjacent.get(sid) || 0) + 1);
                        continue;
                    }
                    const nIdx = idxOf(nx, ny);
                    if (emptyLabel[nIdx] === -1) {
                        emptyLabel[nIdx] = label;
                        stack.push([nx, ny]);
                    }
                }
            }
            return cells;
        };
        for (let x = minX; x <= maxX; x++) {
            if (!isSolid(x, minY) && emptyLabel[idxOf(x, minY)] === -1) floodEmpty(x, minY, -2);
            if (!isSolid(x, maxY) && emptyLabel[idxOf(x, maxY)] === -1) floodEmpty(x, maxY, -2);
        }
        for (let y = minY; y <= maxY; y++) {
            if (!isSolid(minX, y) && emptyLabel[idxOf(minX, y)] === -1) floodEmpty(minX, y, -2);
            if (!isSolid(maxX, y) && emptyLabel[idxOf(maxX, y)] === -1) floodEmpty(maxX, y, -2);
        }

        // Remaining empty components are holes; attach each to the solid
        // component it borders most.
        let holeSeq = 0;
        for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                if (isSolid(x, y) || emptyLabel[idxOf(x, y)] !== -1) continue;
                const holeId = holeSeq++;
                const hole = floodEmpty(x, y, holeId);
                if (hole.area <= 2) continue; // 1-2px hole: brush noise
                if (hole.adjacent.size === 0) continue;
                let ownerId = -1, bestAdjacency = -1;
                hole.adjacent.forEach((count, sid) => {
                    if (components[sid] && components[sid].area <= 2) return;
                    if (count > bestAdjacency) { bestAdjacency = count; ownerId = sid; }
                });
                const owner = components[ownerId];
                if (!owner) continue;
                let holeBoundary = this.traceContour(
                    (px, py) => inRegion(px, py) && emptyLabel[idxOf(px, py)] === holeId,
                    hole.startX, hole.startY, w, h, hole.area);
                if (holeBoundary === null) return null;
                if (holeBoundary.length < 3) {
                    holeBoundary = cellRect(hole.minX, hole.minY, hole.maxX, hole.maxY);
                }
                owner.holes.push(holeBoundary);
            }
        }

        const result = [];
        let solidPixels = 0;
        for (let comp of kept) {
            solidPixels += comp.area;
            let boundary = this.traceContour(
                (px, py) => inRegion(px, py) && solidLabel[idxOf(px, py)] === comp.id,
                comp.startX, comp.startY, w, h, comp.area);
            if (boundary === null) return null;
            if (boundary.length < 3) {
                boundary = cellRect(comp.minX, comp.minY, comp.maxX, comp.maxY);
            }
            result.push({ boundary, holes: comp.holes, area: comp.area, overlap: comp.overlap });
        }
        result.solidPixels = solidPixels;
        return result;
    }

    // Moore boundary tracing. Step budget scales with the component's solid
    // pixel count; returns null when the contour does not close within it.
    traceContour(predicate, startX, startY, w, h, solidCount) {
        const boundary = [];
        let currX = startX, currY = startY;
        const dirs = [
            [0, -1], [1, -1], [1, 0], [1, 1],
            [0, 1], [-1, 1], [-1, 0], [-1, -1]
        ];
        let backDir = 6;
        let stepCount = 0;
        const maxSteps = Math.max(64, (solidCount || (w + h)) * 8 + 16);

        do {
            boundary.push([currX, currY]);
            let foundNext = false;
            for (let i = 0; i < 8; i++) {
                const dirIdx = (backDir + i) % 8;
                const nx = currX + dirs[dirIdx][0];
                const ny = currY + dirs[dirIdx][1];
                if (predicate(nx, ny)) {
                    currX = nx;
                    currY = ny;
                    backDir = (dirIdx + 5) % 8;
                    foundNext = true;
                    break;
                }
            }
            if (!foundNext) {
                return boundary.length === 1 ? boundary : null;
            }
            stepCount++;
            if (stepCount > maxSteps) return null;
        } while (currX !== startX || currY !== startY);

        return boundary;
    }

    perpendicularDistance(p, lineStart, lineEnd) {
        const dx = lineEnd[0] - lineStart[0];
        const dy = lineEnd[1] - lineStart[1];
        if (dx === 0 && dy === 0) {
            return Math.hypot(p[0] - lineStart[0], p[1] - lineStart[1]);
        }
        const num = Math.abs(dy * p[0] - dx * p[1] + lineEnd[0] * lineStart[1] - lineEnd[1] * lineStart[0]);
        const den = Math.hypot(dx, dy);
        return num / den;
    }

    simplifyPolygonRDP(points, epsilon) {
        if (points.length <= 4) return points;
        let dmax = 0, index = 0;
        const end = points.length - 1;
        for (let i = 1; i < end; i++) {
            const d = this.perpendicularDistance(points[i], points[0], points[end]);
            if (d > dmax) { index = i; dmax = d; }
        }
        if (dmax > epsilon) {
            const rec1 = this.simplifyPolygonRDP(points.slice(0, index + 1), epsilon);
            const rec2 = this.simplifyPolygonRDP(points.slice(index), epsilon);
            return rec1.slice(0, rec1.length - 1).concat(rec2);
        } else {
            return [points[0], points[end]];
        }
    }

    onContextMenu(pt, e) {
        if (this.activeTool === 'add_hole') {
            if (this.currentHolePoints.length >= 3) {
                this.closeHole();
            }
            return;
        }
        if (this.currentPolygonPoints.length >= 3) {
            this.closePolygon();
            return;
        }
        if (this.hoveredVertexTarget && this.core.selectedObjectId) {
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj) {
                if (this.hoveredVertexTarget.ring === 'hole' && selectedObj.holes) {
                    const hole = selectedObj.holes[this.hoveredVertexTarget.holeIndex];
                    if (hole) {
                        hole.splice(this.hoveredVertexTarget.index, 1);
                        if (hole.length < 3) {
                            selectedObj.holes.splice(this.hoveredVertexTarget.holeIndex, 1);
                        }
                        this.hoveredVertexTarget = null;
                        this.core.saveAnnotations();
                        this.core.render();
                        return;
                    }
                } else if (this.hoveredVertexTarget.ring === 'outer' && selectedObj.polygon) {
                    if (this.deleteOuterVertex(selectedObj, this.hoveredVertexTarget.index)) {
                        this.hoveredVertexTarget = null;
                        this.core.saveAnnotations();
                    }
                    this.core.render();
                    return;
                }
            }
        }
    }

    closePolygon() {
        if (this.currentPolygonPoints.length < 3) return false;

        // No selected class: never invent a ghost 'object' label. Keep
        // the in-progress points so selecting a class and closing again
        // still works.
        const currentClass = this.getSelectedClass();
        if (!currentClass) {
            this.toast('Please select a Class from the right sidebar first!', 3000);
            this.core.render();
            return false;
        }

        // Prune consecutive/closing duplicates (double-clicks) so the
        // ring that is validated is the ring that gets committed, and a
        // rejected ring stays fixable instead of re-rejecting forever.
        const distinct = [];
        for (const p of this.currentPolygonPoints) {
            const last = distinct[distinct.length - 1];
            if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1e-6) {
                distinct.push([p[0], p[1]]);
            }
        }
        while (distinct.length > 1 &&
               Math.hypot(distinct[0][0] - distinct[distinct.length - 1][0],
                          distinct[0][1] - distinct[distinct.length - 1][1]) <= 1e-6) {
            distinct.pop();
        }

        // Same outer-ring rules as a vertex drag: finite points, area
        // above epsilon, no self-intersection / fold-back. Illegal
        // rings keep editing and save nothing.
        const result = this.validateOuterRing({ polygon: distinct, holes: [] });
        if (!result.ok) {
            this.currentPolygonPoints = distinct;
            this.toast(`Polygon rejected: ${result.reason} Keep editing or press Esc to cancel.`, 3000);
            this.core.render();
            return false;
        }

        const polyObj = {
            id: 'poly_' + Date.now(),
            type: 'polygon',
            label: currentClass,
            polygon: distinct.map(q => [q[0], q[1]]),
            points: distinct.map(q => [q[0], q[1]]),
            holes: [],
            z_order: typeof this.core.nextZOrder === 'function' ? this.core.nextZOrder() : 0,
            attributes: {},
            occluded: false
        };

        this.core.annotations.objects.push(polyObj);
        this.core.selectedObjectId = polyObj.id;
        this.currentPolygonPoints = [];

        this.core.saveAnnotations();
        this.core.render();
        return true;
    }

    polygonSignedArea(points) {
        let sum = 0;
        for (let i = 0; i < points.length; i++) {
            const a = points[i], b = points[(i + 1) % points.length];
            sum += a[0] * b[1] - b[0] * a[1];
        }
        return sum / 2;
    }

    // Validate the outer ring after a vertex drag: finite distinct
    // vertices, area above epsilon, no self-intersection (touching a
    // non-adjacent edge counts), no fold-back spike, and every hole
    // still legal against the new outline. Mouseup only; edge bbox
    // prechecks keep the O(n^2) pair scan cheap on large rings.
    validateOuterRing(obj) {
        const fail = (reason) => ({ ok: false, reason });
        const ring = obj && obj.polygon;
        if (!ring || ring.length < 3) return fail('Polygon needs at least 3 points.');
        for (const p of ring) {
            if (!Number.isFinite(Number(p[0])) || !Number.isFinite(Number(p[1]))) {
                return fail('Polygon points must be finite coordinates.');
            }
        }
        if (Math.abs(this.polygonSignedArea(ring)) <= 0.01) {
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
            if (Math.abs(v1x * v2y - v1y * v2x) <= 1e-9 && v1x * v2x + v1y * v2y > 0) {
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
                if (this.segmentsIntersect(e1.a, e1.b, e2.a, e2.b)) {
                    return fail('Polygon outline must not self-intersect.');
                }
            }
        }
        const holes = obj.holes || [];
        for (let h = 0; h < holes.length; h++) {
            if (!holes[h] || holes[h].length < 3) continue;
            const result = this.validateHole(holes[h], obj, 0, 0, h);
            if (!result.ok) return fail(`Hole no longer fits inside the polygon: ${result.reason}`);
        }
        return { ok: true, reason: '' };
    }

    // Pure validation for a candidate hole ring against its target polygon.
    // Returns { ok, reason, points } with consecutive/closing duplicates removed.
    validateHole(rawPoints, target, imgW, imgH, excludeHoleIndex) {
        const fail = (reason) => ({ ok: false, reason, points: [] });
        if (!target || !target.polygon || target.polygon.length < 3) {
            return fail('Select a polygon annotation first to add an interior hole.');
        }
        const points = [];
        for (let p of (rawPoints || [])) {
            const pt = [Number(p[0]), Number(p[1])];
            if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) return fail('Hole points must be finite coordinates.');
            const last = points[points.length - 1];
            if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) > 1e-6) points.push(pt);
        }
        while (points.length > 1 &&
               Math.hypot(points[0][0] - points[points.length - 1][0],
                          points[0][1] - points[points.length - 1][1]) <= 1e-6) {
            points.pop();
        }
        if (points.length < 3) return fail('A hole needs at least 3 distinct points.');
        // No image-bounds requirement: a hole strictly inside an outer
        // ring that itself extends past the image edge is still valid.
        // (imgW/imgH kept in the signature for callers.)
        if (Math.abs(this.polygonSignedArea(points)) <= 0.01) {
            return fail('Hole area is too small (degenerate outline).');
        }
        const edgesOf = (ring) => ring.map((p, i) => [p, ring[(i + 1) % ring.length]]);
        const holeEdges = edgesOf(points);
        for (let i = 0; i < holeEdges.length; i++) {
            for (let j = i + 1; j < holeEdges.length; j++) {
                const adjacent = (j === i + 1) || (i === 0 && j === holeEdges.length - 1);
                if (!adjacent && this.segmentsIntersect(holeEdges[i][0], holeEdges[i][1], holeEdges[j][0], holeEdges[j][1])) {
                    return fail('Hole outline must not self-intersect.');
                }
            }
        }
        const outerEdges = edgesOf(target.polygon);
        for (let p of points) {
            for (let e of outerEdges) {
                if (this.pointSegmentDistance(p, e[0], e[1]) <= 1e-6) {
                    return fail('Hole points must not touch the polygon outline.');
                }
            }
            if (!this.isPointInPolygon(p, target.polygon)) {
                return fail('Every hole point must lie strictly inside the polygon.');
            }
        }
        for (let he of holeEdges) {
            for (let oe of outerEdges) {
                if (this.segmentsIntersect(he[0], he[1], oe[0], oe[1])) {
                    return fail('Hole outline must not cross or touch the polygon outline.');
                }
            }
        }
        const existingHoles = target.holes || [];
        for (let hi = 0; hi < existingHoles.length; hi++) {
            if (hi === excludeHoleIndex) continue;
            const hole = existingHoles[hi];
            if (!hole || hole.length < 3) continue;
            for (let he of holeEdges) {
                for (let oe of edgesOf(hole)) {
                    if (this.segmentsIntersect(he[0], he[1], oe[0], oe[1])) {
                        return fail('Hole must not intersect an existing hole.');
                    }
                }
            }
            if (points.some(p => this.isPointInPolygon(p, hole)) ||
                hole.some(p => this.isPointInPolygon(p, points))) {
                return fail('Hole must not contain or be contained by an existing hole.');
            }
        }
        return { ok: true, reason: '', points };
    }

    closeHole() {
        if (!this.checkHoleTargetSelection(this.core.selectedObjectId)) {
            this.core.render();
            return;
        }
        const targetId = this.holeTargetId || this.core.selectedObjectId;
        const selectedObj = this.core.annotations.objects ? this.core.annotations.objects.find(o => o.id === targetId) : null;
        if (!selectedObj || selectedObj.type !== 'polygon') {
            this.toast('Select a polygon annotation first to add an interior hole.', 2500);
            return;
        }
        const imgW = this.core.image ? this.core.image.naturalWidth : 0;
        const imgH = this.core.image ? this.core.image.naturalHeight : 0;
        const result = this.validateHole(this.currentHolePoints, selectedObj, imgW, imgH);
        if (!result.ok) {
            // Keep the in-progress points so the user can fix them; save nothing.
            this.toast(result.reason, 3000);
            this.core.render();
            return;
        }
        selectedObj.holes = selectedObj.holes || [];
        selectedObj.holes.push(result.points);
        this.currentHolePoints = [];
        this.holeTargetId = null;
        this.activeTool = 'manual';
        this.updateToolUI();
        this.core.saveAnnotations();
        this.core.render();
        this.toast("Interior hole added to polygon!", 2000);
    }

    isPointInPolygon(point, vs) {
        const x = point[0], y = point[1];
        let inside = false;
        for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
            const xi = vs[i][0], yi = vs[i][1];
            const xj = vs[j][0], yj = vs[j][1];
            const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    isPointInHollowPolygon(point, vs, holes) {
        if (!this.isPointInPolygon(point, vs)) return false;
        if (holes && holes.length > 0) {
            for (let hole of holes) {
                if (hole && hole.length >= 3 && this.isPointInPolygon(point, hole)) {
                    return false;
                }
            }
        }
        return true;
    }

    getColorForClass(label) {
        if (this.core && typeof this.core.classColorFor === 'function') return this.core.classColorFor(label);
        if (typeof window.stringToColor === 'function') return window.stringToColor(label);
        return '#38BDF8';
    }

    render(ctx, annotations, selectedId) {
        // Sidebar re-selection lands here via core.render(): if it moved
        // away from the add-hole target, cancel the pending hole.
        this.checkHoleTargetSelection(
            selectedId !== undefined ? selectedId : this.core.selectedObjectId);
        const objects = (annotations.objects || []).slice()
            .sort((a, b) => ((a.z_order || 0) - (b.z_order || 0)));
        const pr = this.px((this.core && this.core.pointRadius) ? this.core.pointRadius : 4);

        for (let obj of objects) {
            if (obj.type !== 'polygon' || !obj.polygon || obj.polygon.length < 3) continue;
            const isSelected = obj.id === selectedId;
            const isHovered = obj.id === this.hoveredPolygonId;
            const isDragging = isSelected && (this.isDraggingPolygon || this.draggedVertexTarget !== null);
            const classColor = this.getColorForClass(obj.label);

            ctx.beginPath();
            ctx.moveTo(obj.polygon[0][0], obj.polygon[0][1]);
            for (let i = 1; i < obj.polygon.length; i++) {
                ctx.lineTo(obj.polygon[i][0], obj.polygon[i][1]);
            }
            ctx.closePath();
            if (obj.holes && obj.holes.length > 0) {
                for (let hole of obj.holes) {
                    if (hole && hole.length >= 3) {
                        ctx.moveTo(hole[0][0], hole[0][1]);
                        for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                        ctx.closePath();
                    }
                }
            }

            const fillAlpha = isDragging
                ? Math.min(0.60, this.core.maskOpacity + 0.05)
                : (isSelected
                    ? Math.min(0.55, this.core.maskOpacity)
                    : (isHovered
                        ? this.core.fillAlphaForState('hover', 0.65)
                        : this.core.fillAlphaForState('default', 0.45)));
            ctx.fillStyle = this.core.colorWithAlpha(classColor, fillAlpha);
            ctx.fill('evenodd');

            ctx.strokeStyle = isSelected ? '#ffffff' : classColor;
            const baseLw = (this.core && this.core.lineWidth) ? this.core.lineWidth : 2;
            ctx.lineWidth = this.px(isSelected ? baseLw + 1 : (isHovered ? baseLw + 0.5 : baseLw));
            ctx.setLineDash(isDragging ? [this.px(4), this.px(3)] : (obj.occluded ? [this.px(6), this.px(4)] : []));
            ctx.stroke();
            ctx.setLineDash([]);
            if (obj.holes && obj.holes.length > 0) {
                ctx.save();
                ctx.strokeStyle = '#F87171';
                ctx.lineWidth = this.px(isSelected ? 2.0 : 1.5);
                ctx.setLineDash([this.px(4), this.px(3)]);
                obj.holes.forEach(hole => {
                    if (!hole || hole.length < 3) return;
                    ctx.beginPath();
                    ctx.moveTo(hole[0][0], hole[0][1]);
                    for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                    ctx.closePath();
                    ctx.stroke();
                });
                ctx.restore();
            }
            if (this.core.labelVisible(isHovered, isSelected)) {
                const labelText = this.core.labelTextFor(obj);
                const fontSize = this.px(11);
                ctx.save();
                ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
                const tw = ctx.measureText(labelText).width;
                const padX = this.px(5), tagH = fontSize + this.px(4);
                const lx = obj.polygon[0][0], ly = Math.max(tagH, obj.polygon[0][1]);
                ctx.fillStyle = isSelected ? '#FFFFFF' : classColor;
                ctx.fillRect(lx, ly - tagH, tw + padX * 2, tagH);
                if (isHovered && !isSelected) {
                    ctx.strokeStyle = '#FFFFFF';
                    ctx.lineWidth = this.px(1);
                    ctx.strokeRect(lx, ly - tagH, tw + padX * 2, tagH);
                }
                ctx.fillStyle = '#09090B';
                ctx.fillText(labelText, lx + padX, ly - this.px(3));
                ctx.restore();
            }

            if (isHovered && !isSelected && this.hoveredVertexPoint &&
                this.hoveredVertexPoint.objId === obj.id) {
                // Only the vertex actually under the pointer, not all of them.
                ctx.save();
                ctx.fillStyle = '#38BDF8';
                ctx.strokeStyle = '#09090B';
                ctx.lineWidth = this.px(1);
                ctx.beginPath();
                ctx.arc(this.hoveredVertexPoint.x, this.hoveredVertexPoint.y,
                    pr + this.px(1.5), 0, 2 * Math.PI);
                ctx.fill();
                ctx.stroke();
                ctx.restore();
            }

            if (isSelected) {
                const drawVertex = (pt, isVertexHovered, isDragged, fill, hoverFill) => {
                    ctx.save();
                    if (this.isDraggingPolygon) ctx.globalAlpha = 0.7;
                    ctx.fillStyle = isDragged ? '#38bdf8' : (isVertexHovered ? hoverFill : fill);
                    ctx.strokeStyle = isVertexHovered ? '#ffffff' : '#09090b';
                    ctx.lineWidth = this.px(isVertexHovered ? 2.0 : 1.5);
                    ctx.beginPath();
                    ctx.arc(pt[0], pt[1],
                        isDragged ? pr * 1.5 : (isVertexHovered ? pr * 1.4 : pr),
                        0, 2 * Math.PI);
                    ctx.fill();
                    ctx.stroke();
                    ctx.restore();
                };
                // Edge-midpoint markers: double-click one to insert a vertex.
                ctx.save();
                ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
                const drawMidpoints = (ring) => {
                    for (let i = 0; i < ring.length; i++) {
                        const a = ring[i], b = ring[(i + 1) % ring.length];
                        ctx.beginPath();
                        ctx.arc((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, this.px(2.5), 0, 2 * Math.PI);
                        ctx.fill();
                    }
                };
                drawMidpoints(obj.polygon);
                (obj.holes || []).forEach(hole => {
                    if (hole && hole.length >= 3) drawMidpoints(hole);
                });
                ctx.restore();
                for (let i = 0; i < obj.polygon.length; i++) {
                    const isVertexHovered = Boolean(this.hoveredVertexTarget &&
                        this.hoveredVertexTarget.ring === 'outer' && this.hoveredVertexTarget.index === i);
                    const isDragged = Boolean(this.draggedVertexTarget &&
                        this.draggedVertexTarget.ring === 'outer' && this.draggedVertexTarget.index === i);
                    drawVertex(obj.polygon[i], isVertexHovered, isDragged, '#ffffff', '#38bdf8');
                }
                if (obj.holes && obj.holes.length > 0) {
                    for (let h = 0; h < obj.holes.length; h++) {
                        const hole = obj.holes[h];
                        for (let i = 0; i < hole.length; i++) {
                            const isVertexHovered = Boolean(this.hoveredVertexTarget &&
                                this.hoveredVertexTarget.ring === 'hole' &&
                                this.hoveredVertexTarget.holeIndex === h &&
                                this.hoveredVertexTarget.index === i);
                            const isDragged = Boolean(this.draggedVertexTarget &&
                                this.draggedVertexTarget.ring === 'hole' &&
                                this.draggedVertexTarget.holeIndex === h &&
                                this.draggedVertexTarget.index === i);
                            drawVertex(hole[i], isVertexHovered, isDragged, '#f87171', '#fbbf24');
                        }
                    }
                }
            }
        }

        // In-progress polygon / hole outlines.
        const drawDrawingRing = (points, strokeColor, fillColor, firstColor, snapColor) => {
            if (!points || points.length === 0) return;
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(points[0][0], points[0][1]);
            for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
            if (this.hoverPoint) ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y);
            if (fillColor && points.length >= 2) {
                ctx.closePath();
                ctx.fillStyle = fillColor;
                ctx.fill();
                // Rebuild the open path for the dashed stroke.
                ctx.beginPath();
                ctx.moveTo(points[0][0], points[0][1]);
                for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
                if (this.hoverPoint) ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y);
            }
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = this.px(2.0);
            ctx.setLineDash([this.px(6), this.px(4)]);
            ctx.stroke();
            ctx.setLineDash([]);
            const snapping = points.length >= 3 && this.hoverPoint &&
                Math.hypot(this.hoverPoint.x - points[0][0], this.hoverPoint.y - points[0][1]) <= this.px(12);
            if (snapping) {
                ctx.beginPath();
                ctx.arc(points[0][0], points[0][1], this.px(9), 0, 2 * Math.PI);
                ctx.strokeStyle = snapColor;
                ctx.lineWidth = this.px(2);
                ctx.stroke();
            }
            for (let i = 0; i < points.length; i++) {
                ctx.fillStyle = (i === 0) ? firstColor : strokeColor;
                ctx.beginPath();
                ctx.arc(points[i][0], points[i][1], this.px(i === 0 ? 5.5 : 4.5), 0, 2 * Math.PI);
                ctx.fill();
            }
            ctx.restore();
        };
        drawDrawingRing(this.currentPolygonPoints, '#38BDF8', 'rgba(56, 189, 248, 0.10)', '#22C55E', '#22C55E');
        drawDrawingRing(this.currentHolePoints, '#F87171', null, '#EF4444', '#EF4444');

        // Brush trajectory + ring render last, above every object.
        if (this.isPainting && this.brushStrokePoints.length > 0) {
            ctx.save();
            ctx.beginPath();
            ctx.lineWidth = this.px(this.brushRadius * 2);
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.strokeStyle = (this.activeTool === 'brush') ? 'rgba(34, 197, 94, 0.42)' : 'rgba(239, 68, 68, 0.42)';
            ctx.moveTo(this.brushStrokePoints[0][0], this.brushStrokePoints[0][1]);
            for (let i = 1; i < this.brushStrokePoints.length; i++) {
                ctx.lineTo(this.brushStrokePoints[i][0], this.brushStrokePoints[i][1]);
            }
            ctx.stroke();
            ctx.restore();
        }

        if ((this.activeTool === 'brush' || this.activeTool === 'eraser') && this.hoverPoint) {
            const isBrush = this.activeTool === 'brush';
            ctx.save();
            ctx.beginPath();
            ctx.arc(this.hoverPoint.x, this.hoverPoint.y, this.px(this.brushRadius), 0, 2 * Math.PI);
            ctx.strokeStyle = this.isPainting
                ? (isBrush ? '#22C55E' : '#EF4444')
                : (isBrush ? '#F1F5F9' : '#EF4444');
            ctx.lineWidth = this.px(this.isPainting ? 2 : 1.5);
            ctx.fillStyle = isBrush ? 'rgba(241, 245, 249, 0.12)' : 'rgba(239, 68, 68, 0.14)';
            ctx.fill();
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(this.hoverPoint.x, this.hoverPoint.y, this.px(1), 0, 2 * Math.PI);
            ctx.fillStyle = isBrush ? '#F1F5F9' : '#EF4444';
            ctx.fill();
            ctx.restore();
        }
    }
}
