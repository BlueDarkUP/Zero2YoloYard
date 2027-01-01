// DetectionAnnotator — Full Selection, Move & Corner Handle Resizing
class DetectionAnnotator {
    constructor(core) {
        this.core = core;
        this.isDrawing = false;
        this.startX = 0;
        this.startY = 0;
        this.currentBox = null;
        this.drag = null; // { mode: 'move'|'resize', id, handle, snapshot, startPt, moved }
        this.hoveredObjectId = null;
        this._sortedCache = null;

        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible')) return;
            if (window.isSamModeActive || window.isLamModeActive || window.isTrueLamModeActive) return;
            if (this.core.annotator && this.core.annotator !== this) return;
            if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.drag || this.isDrawing) {
                    // Roll the drag / discard the unfinished box.
                    this.cancelCurrent();
                } else if (this.core.selectedObjectId) {
                    this.core.selectedObjectId = null;
                    if (this.core.updateSidebarList) this.core.updateSidebarList();
                    this.core.render();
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

    getObjectHandles(obj) {
        if (!obj || obj.type !== 'bbox' || !obj.bbox) return [];
        const minX = Math.min(obj.bbox[0], obj.bbox[2]);
        const maxX = Math.max(obj.bbox[0], obj.bbox[2]);
        const minY = Math.min(obj.bbox[1], obj.bbox[3]);
        const maxY = Math.max(obj.bbox[1], obj.bbox[3]);
        const midX = (minX + maxX) / 2;
        const midY = (minY + maxY) / 2;

        const handles = [
            { key: 'tl', x: minX, y: minY, cursor: 'nwse-resize' },
            { key: 'tr', x: maxX, y: minY, cursor: 'nesw-resize' },
            { key: 'br', x: maxX, y: maxY, cursor: 'nwse-resize' },
            { key: 'bl', x: minX, y: maxY, cursor: 'nesw-resize' }
        ];

        if (maxX - minX >= 20 && maxY - minY >= 20) {
            handles.push(
                { key: 'tm', x: midX, y: minY, cursor: 'ns-resize' },
                { key: 'bm', x: midX, y: maxY, cursor: 'ns-resize' },
                { key: 'lm', x: minX, y: midY, cursor: 'ew-resize' },
                { key: 'rm', x: maxX, y: midY, cursor: 'ew-resize' }
            );
        }
        return handles;
    }

    getHandleAt(pt, obj) {
        if (!obj) return null;
        const handles = this.getObjectHandles(obj);
        const radius = this.px(10.0);
        let best = null, bestD2 = radius * radius;
        for (const h of handles) {
            const d2 = (pt.x - h.x) ** 2 + (pt.y - h.y) ** 2;
            if (d2 <= bestD2) { bestD2 = d2; best = h; }
        }
        return best;
    }

    toast(message, ms) {
        if (typeof window.showToast === 'function') window.showToast(message, ms || 2500);
    }

    // Cancel semantics: roll a drag back to its snapshot (frame switch).
    cancelCurrent() {
        if (this.drag && this.drag.snapshot) {
            const obj = (this.core.annotations.objects || []).find(o => o.id === this.drag.id);
            if (obj) {
                const snap = JSON.parse(JSON.stringify(this.drag.snapshot));
                Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                Object.assign(obj, snap);
            }
        }
        this.drag = null;
        this.isDrawing = false;
        this.currentBox = null;
        this.hoveredObjectId = null;
        if (this.core && this.core.canvas) this.core.canvas.style.cursor = 'crosshair';
        if (this.core) this.core.render();
    }

    clearHover() {
        this.hoveredObjectId = null;
    }

    // Topmost-first objects, cached: hover fires per mousemove and must
    // not re-sort. The cache key is the objects array identity plus each
    // element's identity and z_order, so push/splice/replace/reorder all
    // invalidate it; validation is one cheap O(n) compare, no allocation.
    sortedDesc() {
        const objects = this.core.annotations.objects || [];
        const cache = this._sortedCache;
        if (cache && cache.src === objects && cache.refs.length === objects.length &&
            cache.refs.every((o, i) => o === objects[i] && cache.zs[i] === objects[i].z_order)) {
            return cache.desc;
        }
        const sorted = this.core.getSortedObjects
            ? this.core.getSortedObjects() : objects.slice();
        const desc = sorted.slice().reverse();
        this._sortedCache = {
            src: objects,
            refs: objects.slice(),
            zs: objects.map(o => o.z_order),
            desc
        };
        return desc;
    }

    // Round a resized axis [lo, hi] to integers without breaking the
    // size floor or inflating past the original size when the drag is
    // clamped at that floor (fractional original < 4px: integer rounding
    // would give either < floor or > original, so keep exact coords).
    roundResizeAxis(lo, hi, minSize, origSize, movingLo) {
        const rlo = Math.round(lo), rhi = Math.round(hi);
        const width = hi - lo, rWidth = rhi - rlo;
        if (width <= minSize + 1e-9 && (rWidth < minSize || rWidth > origSize)) {
            return [lo, hi];
        }
        if (rWidth < minSize) {
            // Expand the moving edge just enough to reach the floor; the
            // fixed edge stays where rounding put it.
            return movingLo
                ? [rhi - Math.ceil(minSize), rhi]
                : [rlo, rlo + Math.ceil(minSize)];
        }
        return [rlo, rhi];
    }

    drawHandles(ctx, handles) {
        if (!handles || !handles.length) return;
        const r = this.px(4.5);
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

    onMouseDown(pt, e) {
        if (e.button !== 0 || this.core.isSpacePressed) return;

        // 1. Check handles of selected object
        const selObj = this.core.getSelectedObject ? this.core.getSelectedObject() : null;
        if (selObj && selObj.type === 'bbox') {
            const h = this.getHandleAt(pt, selObj);
            if (h) {
                this.drag = {
                    mode: 'resize',
                    id: selObj.id,
                    handle: h,
                    snapshot: JSON.parse(JSON.stringify(selObj)),
                    startPt: { x: pt.x, y: pt.y },
                    moved: false
                };
                this.core.render();
                return;
            }
        }

        // 2. Handles of any object: nearest wins (topmost-first scan).
        const objects = this.sortedDesc();
        let bestHandle = null, bestHandleObj = null, bestHandleD2 = Infinity;
        for (const o of objects) {
            if (o.type !== 'bbox') continue;
            if (selObj && o.id === selObj.id) continue;
            const h = this.getHandleAt(pt, o);
            if (!h) continue;
            const d2 = (pt.x - h.x) ** 2 + (pt.y - h.y) ** 2;
            if (d2 < bestHandleD2) { bestHandleD2 = d2; bestHandle = h; bestHandleObj = o; }
        }
        if (bestHandleObj) {
            this.core.selectedObjectId = bestHandleObj.id;
            this.drag = {
                mode: 'resize',
                id: bestHandleObj.id,
                handle: bestHandle,
                snapshot: JSON.parse(JSON.stringify(bestHandleObj)),
                startPt: { x: pt.x, y: pt.y },
                moved: false
            };
            if (this.core.updateSidebarList) this.core.updateSidebarList();
            this.core.render();
            return;
        }

        // 3. Check inside any object to select and drag-move (topmost first)
        for (const o of objects) {
            if (o.type === 'bbox' && o.bbox) {
                const minX = Math.min(o.bbox[0], o.bbox[2]);
                const maxX = Math.max(o.bbox[0], o.bbox[2]);
                const minY = Math.min(o.bbox[1], o.bbox[3]);
                const maxY = Math.max(o.bbox[1], o.bbox[3]);
                if (pt.x >= minX && pt.x <= maxX && pt.y >= minY && pt.y <= maxY) {
                    this.core.selectedObjectId = o.id;
                    this.drag = {
                        mode: 'move',
                        id: o.id,
                        snapshot: JSON.parse(JSON.stringify(o)),
                        startPt: { x: pt.x, y: pt.y },
                        moved: false
                    };
                    if (this.core.updateSidebarList) this.core.updateSidebarList();
                    this.core.render();
                    return;
                }
            }
        }

        // 4. Clicked empty space: deselect or start drawing
        this.core.selectedObjectId = null;
        if (this.core.updateSidebarList) this.core.updateSidebarList();

        const currentClass = this.core.selectedClass || (typeof window.activeClass !== 'undefined' ? window.activeClass : null);
        if (!currentClass) {
            if (typeof window.showToast === 'function') window.showToast('Please select a category first!', 2000);
            return;
        }

        this.isDrawing = true;
        this.startX = pt.x;
        this.startY = pt.y;
        this.currentBox = {
            id: 'bbox_' + Date.now() + '_' + Math.random().toString(36).substring(2, 7),
            type: 'bbox',
            label: currentClass,
            bbox: [pt.x, pt.y, pt.x, pt.y],
            z_order: this.core.nextZOrder ? this.core.nextZOrder() : 0,
            attributes: {},
            occluded: false
        };
        this.core.render();
    }

    onMouseMove(pt, e) {
        if (this.drag) {
            const dx = pt.x - this.drag.startPt.x;
            const dy = pt.y - this.drag.startPt.y;
            const obj = (this.core.annotations.objects || []).find(o => o.id === this.drag.id);
            if (Math.hypot(dx, dy) <= 0.5) {
                // Within the moved threshold geometry must not change at
                // all (resize rounding alone would shift fractional
                // coords on a plain click). Restore the snapshot if an
                // earlier move already applied.
                if (this.drag.moved && obj && this.drag.snapshot) {
                    const snap = JSON.parse(JSON.stringify(this.drag.snapshot));
                    Object.keys(obj).forEach(k => { if (!(k in snap)) delete obj[k]; });
                    Object.assign(obj, snap);
                    this.core.render();
                }
                return;
            }
            this.drag.moved = true;
            if (obj && obj.bbox) {
                if (this.drag.mode === 'resize') {
                    const [sx1, sy1, sx2, sy2] = this.drag.snapshot.bbox;
                    const minX = Math.min(sx1, sx2), maxX = Math.max(sx1, sx2);
                    const minY = Math.min(sy1, sy2), maxY = Math.max(sy1, sy2);
                    let x1 = minX, y1 = minY, x2 = maxX, y2 = maxY;
                    const key = this.drag.handle.key;

                    if (key === 'tl') { x1 = pt.x; y1 = pt.y; }
                    else if (key === 'tr') { x2 = pt.x; y1 = pt.y; }
                    else if (key === 'br') { x2 = pt.x; y2 = pt.y; }
                    else if (key === 'bl') { x1 = pt.x; y2 = pt.y; }
                    else if (key === 'tm') { y1 = pt.y; }
                    else if (key === 'bm') { y2 = pt.y; }
                    else if (key === 'lm') { x1 = pt.x; }
                    else if (key === 'rm') { x2 = pt.x; }

                    // Floor min(4, original): no degenerate/inflated resize.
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
                } else if (this.drag.mode === 'move') {
                    const snap = this.drag.snapshot.bbox;
                    obj.bbox = [
                        Math.round(snap[0] + dx),
                        Math.round(snap[1] + dy),
                        Math.round(snap[2] + dx),
                        Math.round(snap[3] + dy)
                    ];
                }
                this.core.render();
                return;
            }
        }

        if (this.isDrawing && this.currentBox) {
            this.currentBox.bbox = [
                Math.round(Math.min(this.startX, pt.x)),
                Math.round(Math.min(this.startY, pt.y)),
                Math.round(Math.max(this.startX, pt.x)),
                Math.round(Math.max(this.startY, pt.y))
            ];
            this.core.render();
            return;
        }

        // Hover: one pass over the cached topmost-first order with cheap
        // bbox compares only. Handles are probed just for the selected
        // object and the hover candidates (topmost body hit / topmost
        // bbox-near object), never for every object on every mousemove.
        if (this.core && this.core.canvas) {
            const selObj = this.core.getSelectedObject ? this.core.getSelectedObject() : null;
            const handlePad = this.px(10);
            let bodyHit = null, nearHit = null;
            for (const o of this.sortedDesc()) {
                if (o.type !== 'bbox' || !o.bbox) continue;
                const minX = Math.min(o.bbox[0], o.bbox[2]);
                const maxX = Math.max(o.bbox[0], o.bbox[2]);
                const minY = Math.min(o.bbox[1], o.bbox[3]);
                const maxY = Math.max(o.bbox[1], o.bbox[3]);
                if (!nearHit && pt.x >= minX - handlePad && pt.x <= maxX + handlePad &&
                    pt.y >= minY - handlePad && pt.y <= maxY + handlePad) {
                    nearHit = o;
                }
                if (!bodyHit && pt.x >= minX && pt.x <= maxX && pt.y >= minY && pt.y <= maxY) {
                    bodyHit = o;
                }
                if (bodyHit && nearHit) break;
            }
            const prevHovered = this.hoveredObjectId;
            this.hoveredObjectId = bodyHit ? bodyHit.id : null;
            let hoverHandle = selObj ? this.getHandleAt(pt, selObj) : null;
            if (!hoverHandle) {
                let bestD2 = Infinity;
                for (const cand of [bodyHit, nearHit]) {
                    if (!cand || (selObj && cand.id === selObj.id)) continue;
                    const h = this.getHandleAt(pt, cand);
                    if (!h) continue;
                    const d2 = (pt.x - h.x) ** 2 + (pt.y - h.y) ** 2;
                    if (d2 < bestD2) { bestD2 = d2; hoverHandle = h; }
                }
            }
            if (hoverHandle && hoverHandle.cursor) {
                this.core.canvas.style.cursor = hoverHandle.cursor;
            } else {
                this.core.canvas.style.cursor = bodyHit ? 'move' : 'crosshair';
            }
            if (prevHovered !== this.hoveredObjectId) this.core.render();
        }
    }

    onMouseUp(pt, e) {
        if (this.drag) {
            if (this.drag.moved) {
                this.core.saveAnnotations();
                if (this.core.onAnnotationsChanged) this.core.onAnnotationsChanged(this.core.annotations);
            }
            this.drag = null;
            if (this.core.updateSidebarList) this.core.updateSidebarList();
            this.core.render();
            return;
        }

        if (this.isDrawing && this.currentBox) {
            this.isDrawing = false;
            const [x1, y1, x2, y2] = this.currentBox.bbox;
            const bw = Math.abs(x2 - x1), bh = Math.abs(y2 - y1);
            if (Math.hypot(pt.x - this.startX, pt.y - this.startY) < 2) {
                // Plain click on empty space: silently cancel, no toast.
            } else if (bw < 6 && bh < 6) {
                this.toast('Bounding box too small to create (drag a larger area).', 2200);
            } else if (bw * bh <= 4) {
                this.toast(`Bounding box rejected: near-zero area (${Math.round(bw)}x${Math.round(bh)}).`, 2200);
            } else {
                this.core.annotations.objects.push(this.currentBox);
                this.core.selectedObjectId = this.currentBox.id;
                this.core.saveAnnotations();
                if (this.core.updateSidebarList) this.core.updateSidebarList();
                if (this.core.onAnnotationsChanged) this.core.onAnnotationsChanged(this.core.annotations);
            }
            this.currentBox = null;
            this.core.render();
        }
    }

    render(ctx, annotations, selectedId) {
        const objects = annotations.objects || [];
        for (let obj of objects) {
            if (obj.type !== 'bbox' || !obj.bbox) continue;
            const [x1, y1, x2, y2] = obj.bbox;
            const isSelected = obj.id === selectedId;
            const labelText = obj.label != null ? String(obj.label) : '(No category)';

            ctx.strokeStyle = isSelected ? '#ffffff' : '#e4e4e7';
            const baseLw = (this.core && this.core.lineWidth) ? this.core.lineWidth : 2;
            ctx.lineWidth = this.px(isSelected ? (baseLw + 1) : baseLw);
            ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));

            ctx.fillStyle = isSelected ? 'rgba(255, 255, 255, 0.15)' : 'rgba(255, 255, 255, 0.05)';
            ctx.fillRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));

            const isHovered = obj.id === this.hoveredObjectId;
            const labelVisible = (this.core && typeof this.core.labelVisible === 'function')
                ? this.core.labelVisible(isHovered, isSelected)
                : ((this.core && this.core.labelDisplayMode) === 'never' ? false
                    : (this.core && this.core.labelDisplayMode) === 'always' ? true
                    : Boolean(isHovered || isSelected));
            if (labelVisible) {
                const fontSize = this.px(12);
                const tagH = Math.round(fontSize * 1.5);
                const padX = Math.round(this.px(5));
                ctx.font = `bold ${fontSize}px "JetBrains Mono", monospace`;
                ctx.fillStyle = isSelected ? '#ffffff' : '#e4e4e7';
                const minX = Math.min(x1, x2), minY = Math.min(y1, y2);
                ctx.fillRect(minX, Math.max(0, minY - tagH), ctx.measureText(labelText).width + (padX * 2), tagH);
                ctx.fillStyle = '#09090b';
                ctx.fillText(labelText, minX + padX, Math.max(fontSize, minY - Math.round(fontSize * 0.25)));
            }

            if (isSelected) {
                this.drawHandles(ctx, this.getObjectHandles(obj));
            }
        }

        if (this.currentBox) {
            const [x1, y1, x2, y2] = this.currentBox.bbox;
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = this.px(2.0);
            ctx.setLineDash([this.px(5), this.px(5)]);
            ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
            ctx.setLineDash([]);
        }
    }
}
