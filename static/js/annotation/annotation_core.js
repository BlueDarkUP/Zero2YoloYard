// AnnotationCore
class AnnotationCore {
    constructor(options) {
        this.canvas = options.canvas;
        this.ctx = this.canvas.getContext('2d');
        this.videoUuid = options.videoUuid;
        this.annotationType = options.annotationType || 'segmentation';

        this.currentFrame = 0;
        this.image = document.getElementById('frame-image') || new Image();

        this.zoom = 1.0;
        this.panX = 0;
        this.panY = 0;
        this.isPanning = false;
        this.startPanX = 0;
        this.startPanY = 0;
        this.isSpacePressed = false;

        this.annotations = {
            objects: [],
            classifications: []
        };
        this.history = [];
        this.historyIndex = -1;

        this.selectedObjectId = null;
        this.selectedClass = null;
        this.annotator = null;

        const s = window.currentSettings || {};
        this.lineWidth = s.canvas_line_width || 2;
        this.pointRadius = s.canvas_point_radius || 4;
        this.maskOpacity = (s.canvas_mask_opacity !== undefined) ? s.canvas_mask_opacity : 0.35;
        this.zoomStep = (s.canvas_zoom_step !== undefined) ? parseFloat(s.canvas_zoom_step) : 1.15;
        this.showCrosshair = s.canvas_show_crosshair === true;
        this.invertZoom = s.canvas_invert_zoom === true;
        this.labelDisplayMode = s.canvas_label_display_mode || 'hover';
        this.historyLimit = s.canvas_history_limit || 50;
        this.currentMousePos = null;
        this._fetchSeq = 0;
        this._canvasFrame = null;
        this._isSaving = false;
        this._frameStates = new Map();
        this._saveQueue = new Set();
        this._savePumpPromise = null;
        this._pendingSaves = new Map();
        this._frameVersions = new Map();
        this._inFlightSaveFrame = null;
        this._inFlightSaveSnapshot = null;
        this._failedSaves = new Map();
        this._conflictSaves = new Map();
        this._savePromise = null;
        this._loadSeq = 0;

        this.initEvents();
        this.bindClassRegistry();
    }

    saveStateToHistory() {
        this.history = this.history.slice(0, this.historyIndex + 1);
        this.history.push(JSON.parse(JSON.stringify(this.annotations)));
        if (this.history.length > (this.historyLimit || 50)) {
            this.history.shift();
        }
        this.historyIndex = this.history.length - 1;
        const st = this._getFrameState(this.currentFrame);
        if (this._canvasFrame === this.currentFrame && st.status === 'failed' && st.dirtySnapshot) {
            const curStr = JSON.stringify(this.annotations);
            if (curStr !== st.dirtySnapshot.annotationsJson) {
                // Newer user edit synced via history: it is no longer the failed
                // conflict-restore snapshot, so restore must not swallow it (P10).
                st.dirtySnapshot.fromConflictResolution = false;
            }
            st.editGen += 1;
            st.dirtySnapshot.annotationsJson = curStr;
            st.dirtySnapshot.editGen = st.editGen;
        }
    }

    undo() {
        if (this._canvasFrame !== this.currentFrame) {
            return;
        }
        if (this.historyIndex > 0) {
            this.historyIndex--;
            this.annotations = JSON.parse(JSON.stringify(this.history[this.historyIndex]));
            this.selectedObjectId = null;
            this.saveAnnotations(false);
            this.updateSidebarList();
            this.render();
            if (typeof window.showToast === 'function') {
                window.showToast('↩️ Undone', 1000);
            }
        }
    }

    redo() {
        if (this._canvasFrame !== this.currentFrame) {
            return;
        }
        if (this.historyIndex < this.history.length - 1) {
            this.historyIndex++;
            this.annotations = JSON.parse(JSON.stringify(this.history[this.historyIndex]));
            this.selectedObjectId = null;
            this.saveAnnotations(false);
            this.updateSidebarList();
            this.render();
            if (typeof window.showToast === 'function') {
                window.showToast('↪️ Redone', 1000);
            }
        }
    }

    setAnnotator(annotatorInstance) {
        this.annotator = annotatorInstance;
    }

    getObjects() {
        return (this.annotations && Array.isArray(this.annotations.objects)) ? this.annotations.objects : [];
    }

    getSortedObjects() {
        return this.getObjects().slice().sort((a, b) => {
            const za = (a.z_order === undefined || a.z_order === null) ? 0 : Number(a.z_order);
            const zb = (b.z_order === undefined || b.z_order === null) ? 0 : Number(b.z_order);
            return za - zb;
        });
    }

    nextZOrder() {
        let max = -1;
        this.getObjects().forEach(o => {
            const z = (o.z_order === undefined || o.z_order === null) ? 0 : Number(o.z_order);
            if (z > max) max = z;
        });
        return max + 1;
    }

    getSelectedObject() {
        return this.getObjects().find(o => o.id === this.selectedObjectId) || null;
    }

    reorderSelected(action) {
        if (!this.guardFrameReady('reorder objects')) return;
        const objects = this.getSortedObjects();
        const target = this.getSelectedObject();
        if (!target) return;
        let idx = objects.indexOf(target);
        if (action === 'front') {
            objects.splice(idx, 1); objects.push(target);
        } else if (action === 'back') {
            objects.splice(idx, 1); objects.unshift(target);
        } else if (action === 'forward' && idx < objects.length - 1) {
            [objects[idx], objects[idx + 1]] = [objects[idx + 1], objects[idx]];
        } else if (action === 'backward' && idx > 0) {
            [objects[idx], objects[idx - 1]] = [objects[idx - 1], objects[idx]];
        }
        objects.forEach((o, i) => { o.z_order = i; });
        this.annotations.objects = objects;
        this.saveAnnotations();
        this.updateSidebarList();
        if (this.annotator && typeof this.annotator.updateSidebarList === 'function') {
            this.annotator.updateSidebarList();
        }
        this.render();
    }

    // ---- Duplicate / copy-to-adjacent-frame (all core modes) ----
    // Duplicate: deep copy, new id, small offset, attributes kept,
    // track identity cleared (a duplicate is a new track, like a
    // brush split piece). Copy to prev/next frame: same id kept on
    // purpose, so the copy seeds an interpolation track; an existing
    // same-id object on the target frame is replaced.
    _offsetObjectGeometry(obj, dx, dy) {
        const movePt = (p) => {
            if (Array.isArray(p) && p.length >= 2) { p[0] = Math.round(p[0] + dx); p[1] = Math.round(p[1] + dy); }
        };
        const movePts = (pts) => { if (Array.isArray(pts)) pts.forEach(movePt); };
        if (Array.isArray(obj.bbox) && obj.bbox.length === 4) {
            obj.bbox = [obj.bbox[0] + dx, obj.bbox[1] + dy, obj.bbox[2] + dx, obj.bbox[3] + dy]
                .map(v => Math.round(v));
        }
        // Polygon mirrors: a points ring that is not an exact mirror of
        // polygon is separate data; move each stored ring once. Shared
        // array references (points === polygon) must not move twice.
        const movedArrays = new Set();
        const movePtsOnce = (pts) => {
            if (!Array.isArray(pts) || movedArrays.has(pts)) return;
            movedArrays.add(pts); movePts(pts);
        };
        movePtsOnce(obj.points);
        movePtsOnce(obj.polygon);
        if (Array.isArray(obj.holes)) obj.holes.forEach(movePtsOnce);
        if (obj.ellipse && typeof obj.ellipse === 'object') {
            const el = obj.ellipse;
            const cxKey = ('cx' in el) ? 'cx' : (('x' in el) ? 'x' : 'cx');
            const cyKey = ('cy' in el) ? 'cy' : (('y' in el) ? 'y' : 'cy');
            el[cxKey] = Math.round((+el[cxKey] || 0) + dx);
            el[cyKey] = Math.round((+el[cyKey] || 0) + dy);
            if ('cx' in el && 'x' in el) el.x = el.cx;
            if ('cy' in el && 'y' in el) el.y = el.cy;
            const rot = (el.rotation !== undefined ? el.rotation
                : (el.rotation_deg !== undefined ? el.rotation_deg : obj.rotation));
            if (rot !== undefined) {
                el.rotation = rot;
                if ('rotation_deg' in el) el.rotation_deg = rot;
                obj.rotation = rot;
            }
            // Center-point mirror follows the ellipse center.
            if (obj.type === 'ellipse' && Array.isArray(obj.points) &&
                obj.points.length === 1) {
                obj.points = [[el[cxKey], el[cyKey]]];
            }
        }
        if (obj.cuboid && typeof obj.cuboid === 'object') {
            movePtsOnce(obj.cuboid.points);
            movePtsOnce(obj.cuboid.corners_2d);
            movePtsOnce(obj.cuboid.points2d);
            // Metric (non-image) center is not in pixels: a 2D offset
            // moves only the projected corners, never center/location.
            const system = String(obj.cuboid.coordinate_system || 'image')
                .trim().toLowerCase();
            if (!system || system === 'image') {
                ['center', 'location'].forEach(k => {
                    const v = obj.cuboid[k];
                    if (Array.isArray(v) && v.length >= 2) {
                        v[0] = Math.round(v[0] + dx);
                        v[1] = Math.round(v[1] + dy);
                    } else if (v && typeof v === 'object') {
                        if (Number.isFinite(Number(v.x))) v.x = Math.round(Number(v.x) + dx);
                        if (Number.isFinite(Number(v.y))) v.y = Math.round(Number(v.y) + dy);
                    }
                });
            }
        }
        if (obj.obb) {
            movePts(obj.obb.corners);
            if (typeof obj.obb.cx === 'number') obj.obb.cx = Math.round(obj.obb.cx + dx);
            if (typeof obj.obb.cy === 'number') obj.obb.cy = Math.round(obj.obb.cy + dy);
        }
        if (Array.isArray(obj.keypoints)) {
            obj.keypoints.forEach(k => { k.x = Math.round(k.x + dx); k.y = Math.round(k.y + dy); });
        }
        return obj;
    }

    makeDuplicate(source) {
        const copy = JSON.parse(JSON.stringify(source));
        const type = copy.type || 'bbox';
        copy.id = `${type}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
        if (copy.track_id !== undefined) copy.track_id = null;
        copy.z_order = this.nextZOrder();
        const off = Math.min(40, Math.max(4, Math.round(this.screenToCanvasPx(12))));
        return this._offsetObjectGeometry(copy, off, off);
    }

    duplicateObjectById(id) {
        if (!this.guardFrameReady('duplicate objects')) return null;
        // An explicit id that is gone (stale list row) is an error, not
        // a reason to silently duplicate whatever is selected instead.
        const source = (id === null || id === undefined)
            ? this.getSelectedObject()
            : this.getObjects().find(o => o.id === id);
        if (!source) {
            if (typeof window.showToast === 'function') {
                window.showToast((id === null || id === undefined)
                    ? 'Select an object first to duplicate it (Ctrl+D).'
                    : 'That object no longer exists on this frame; nothing was duplicated.', 2600);
            }
            return null;
        }
        const copy = this.makeDuplicate(source);
        this.annotations.objects.push(copy);
        this.selectedObjectId = copy.id;
        this.saveAnnotations();
        this.updateSidebarList();
        if (this.annotator && typeof this.annotator.updateSidebarList === 'function') {
            this.annotator.updateSidebarList();
        }
        this.render();
        if (typeof window.showToast === 'function') {
            window.showToast(`Duplicated ${(copy.type || 'object').toUpperCase()} [${copy.label || ''}]`, 1600);
        }
        return copy;
    }

    duplicateSelectedObject() {
        return this.duplicateObjectById(this.selectedObjectId);
    }

    _frameBounds() {
        const slider = (typeof document !== 'undefined') ? document.getElementById('frame-slider') : null;
        if (!slider) return null;
        const min = parseInt(slider.min, 10), max = parseInt(slider.max, 10);
        return (Number.isInteger(min) && Number.isInteger(max)) ? { min, max } : null;
    }

    async _fetchFrameAnnotations(frameNum) {
        const res = await fetch(`/getFrameAnnotations?video_uuid=${encodeURIComponent(this.videoUuid)}&frame_number=${frameNum}`);
        let data = null;
        try { data = await res.json(); } catch (_e) { /* handled below */ }
        if (!res.ok || !data || data.success !== true || !Number.isInteger(data.version)) {
            throw new Error((data && data.message) || `HTTP ${res.status}`);
        }
        let ann = data.annotations;
        if (typeof ann === 'string') ann = JSON.parse(ann);
        if (!ann || typeof ann !== 'object' || Array.isArray(ann)) ann = { objects: [], classifications: [] };
        if (!Array.isArray(ann.objects)) ann.objects = [];
        if (!Array.isArray(ann.classifications)) ann.classifications = [];
        return { annotations: ann, version: data.version };
    }

    async _postFrameAnnotations(frameNum, ann, expectedVersion) {
        const res = await fetch('/saveFrameAnnotations', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                video_uuid: this.videoUuid,
                frame_number: frameNum,
                annotations_json: JSON.stringify(ann),
                expected_version: expectedVersion
            })
        });
        let data = null;
        try { data = await res.json(); } catch (_e) { /* handled below */ }
        if (!res.ok || !data || data.success !== true) {
            const err = new Error((data && data.message) || `HTTP ${res.status}`);
            err.conflict = Boolean(data && data.conflict) || res.status === 409;
            throw err;
        }
        return data;
    }

    // Shared guard + write path for copy-to-adjacent-frame. `mutate`
    // edits the fetched target annotations in place and returns a
    // short result word for the toast, or null to cancel (the user
    // declined replacing existing target content). The source frame
    // is flushed first so the copy is built from saved content, and
    // a target frame with unsaved / conflicted local state is
    // refused, never clobbered.
    async _copyToAdjacentFrame(delta, mutate, whatLabel) {
        if (!this.guardFrameReady('copy to another frame')) return false;
        const sourceFrame = this.currentFrame;
        const targetFrame = sourceFrame + delta;
        const bounds = this._frameBounds();
        if (bounds && (targetFrame < bounds.min || targetFrame > bounds.max)) {
            if (typeof window.showToast === 'function') {
                window.showToast(delta < 0 ? 'Already at the first frame.' : 'Already at the last frame.', 2200);
            }
            return false;
        }
        const targetState = this._frameStates ? this._frameStates.get(targetFrame) : null;
        if (targetState && (targetState.dirtySnapshot || targetState.conflictSnapshot)) {
            if (typeof window.showToast === 'function') {
                window.showToast(`Frame #${targetFrame} has unsaved or conflicted edits; resolve them before copying onto it.`, 3500);
            }
            return false;
        }
        try {
            if (typeof this.flushSaves === 'function') {
                const flushed = await this.flushSaves();
                const blockers = ((flushed && flushed.failedFrames) || [])
                    .concat((flushed && flushed.conflictFrames) || []);
                if (flushed && (!flushed.success && (flushed.timeout ||
                        blockers.includes(sourceFrame)))) {
                    if (typeof window.showToast === 'function') {
                        window.showToast(`Copy aborted: frame #${sourceFrame} could not be saved first; resolve its save/conflict, then copy again.`, 4000);
                    }
                    return false;
                }
            }
            const fetched = await this._fetchFrameAnnotations(targetFrame);
            const resultWord = await mutate(fetched.annotations, targetFrame);
            if (resultWord === null || resultWord === false) return false;
            const saved = await this._postFrameAnnotations(targetFrame, fetched.annotations, fetched.version);
            if (this._frameVersions && Number.isInteger(saved.version)) {
                this._frameVersions.set(targetFrame, saved.version);
            }
            if (targetState && Number.isInteger(saved.version)) targetState.version = saved.version;
            if (typeof window.showToast === 'function') {
                window.showToast(`${whatLabel} ${resultWord} on frame #${targetFrame} (same ID, interpolation seed).`, 2800);
            }
            return true;
        } catch (err) {
            if (typeof window.showToast === 'function') {
                window.showToast(err && err.conflict
                    ? `Copy failed: frame #${targetFrame} changed elsewhere (conflict); nothing was overwritten.`
                    : `Copy to frame #${targetFrame} failed: ${(err && err.message) || err}`, 4000);
            }
            return false;
        }
    }

    copyObjectToFrame(id, delta) {
        const source = (id === null || id === undefined)
            ? this.getSelectedObject()
            : this.getObjects().find(o => o.id === id);
        if (!source) {
            if (typeof window.showToast === 'function') {
                window.showToast((id === null || id === undefined)
                    ? 'Select an object first to copy it to an adjacent frame.'
                    : 'That object no longer exists on this frame; nothing was copied.', 2600);
            }
            return Promise.resolve(false);
        }
        const snapshot = JSON.parse(JSON.stringify(source));
        return this._copyToAdjacentFrame(delta, async (ann, targetFrame) => {
            const idx = ann.objects.findIndex(o => o.id === snapshot.id);
            if (idx >= 0) {
                // Whole-object replacement on the target is never silent.
                if (typeof window.z2yConfirm !== 'function' ||
                    !(await window.z2yConfirm(
                        `Frame #${targetFrame} already has this object (same ID). Replace it entirely with the copy from this frame?`))) {
                    return null;
                }
                if (ann.objects[idx].z_order !== undefined) {
                    snapshot.z_order = ann.objects[idx].z_order;
                }
                ann.objects[idx] = snapshot;
                return 'updated';
            }
            let maxZ = -1;
            ann.objects.forEach(o => {
                const z = Number(o && o.z_order);
                if (Number.isFinite(z) && z > maxZ) maxZ = z;
            });
            snapshot.z_order = maxZ + 1;
            ann.objects.push(snapshot);
            return 'copied';
        }, `${(snapshot.type || 'object').toUpperCase()} [${snapshot.label || ''}]`);
    }

    copySelectedToFrame(delta) {
        return this.copyObjectToFrame(this.selectedObjectId, delta);
    }

    // Classification mode: the frame tags + frame attributes are the
    // copyable unit (there is no selected object).
    copyFrameTagsToFrame(delta) {
        const classifications = (this.annotations.classifications || []).slice();
        const attributes = this.annotations.attributes
            ? JSON.parse(JSON.stringify(this.annotations.attributes)) : null;
        return this._copyToAdjacentFrame(delta, async (ann, targetFrame) => {
            const targetTags = Array.isArray(ann.classifications) ? ann.classifications : [];
            const targetAttrs = (ann.attributes && typeof ann.attributes === 'object')
                ? ann.attributes : {};
            const differs = JSON.stringify(targetTags) !== JSON.stringify(classifications) ||
                JSON.stringify(targetAttrs) !== JSON.stringify(attributes || {});
            if (differs && (targetTags.length || Object.keys(targetAttrs).length)) {
                if (typeof window.z2yConfirm !== 'function' ||
                    !(await window.z2yConfirm(
                        `Frame #${targetFrame} already has frame tags/attributes. Replace them entirely with this frame's?`))) {
                    return null;
                }
            }
            ann.classifications = classifications.slice();
            if (attributes && Object.keys(attributes).length) ann.attributes = JSON.parse(JSON.stringify(attributes));
            else delete ann.attributes;
            return 'copied';
        }, 'Frame tags');
    }

    // Duplicate / copy-prev / copy-next buttons for object lists.
    appendObjectActionButtons(container, obj) {
        const mk = (icon, title, fn) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'btn btn-sm btn-link p-0 px-1 text-muted';
            b.innerHTML = `<i class="bi ${icon}"></i>`;
            b.title = title;
            b.onclick = (e) => { e.stopPropagation(); fn(); };
            container.appendChild(b);
            return b;
        };
        mk('bi-files', 'Duplicate (Ctrl+D)', () => this.duplicateObjectById(obj.id));
        mk('bi-box-arrow-left', 'Copy to previous frame, same ID (Ctrl+Shift+Left)', () => this.copyObjectToFrame(obj.id, -1));
        mk('bi-box-arrow-right', 'Copy to next frame, same ID (Ctrl+Shift+Right)', () => this.copyObjectToFrame(obj.id, 1));
    }

    bindClassRegistry() {
        const self = this;
        $(document).on('click', '#class-list .class-item-clickable', function() {
            setTimeout(() => {
                if (typeof activeClass !== 'undefined' && activeClass) {
                    self.selectedClass = activeClass;
                } else {
                    self.selectedClass = null;
                }
            }, 50);
        });
    }

    initEvents() {
        const container = this.canvas.parentElement;

        window.addEventListener('keydown', (e) => {
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey &&
                String(e.key || '').toLowerCase() === 'd') {
                if ($('.modal.show').length || $('#keybind-modal').is(':visible')) return;
                e.preventDefault();
                if (this.annotationType !== 'classification') this.duplicateSelectedObject();
                return;
            }
            if ((e.ctrlKey || e.metaKey) && e.shiftKey && !e.altKey &&
                (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
                if ($('.modal.show').length || $('#keybind-modal').is(':visible')) return;
                e.preventDefault();
                const delta = e.key === 'ArrowLeft' ? -1 : 1;
                if (this.annotationType === 'classification') this.copyFrameTagsToFrame(delta);
                else this.copySelectedToFrame(delta);
                return;
            }
            if (e.code === 'Space' && !this.isSpacePressed) {
                e.preventDefault();
                this.isSpacePressed = true;
                this.canvas.style.cursor = 'grab';
            }
        });

        window.addEventListener('keyup', (e) => {
            if (e.code === 'Space') {
                this.isSpacePressed = false;
                this._restoreCursorAfterPan();
            }
        });

        container.addEventListener('wheel', (e) => {
            e.preventDefault();
            const canvasContainer = document.getElementById('canvas-container');
            
            if (!e.deltaY) return;
            const step = this.zoomStep || 1.15;
            const mag = Math.min(3, Math.abs(e.deltaY) / 100) || 1;
            const zoomIn = this.invertZoom ? e.deltaY > 0 : e.deltaY < 0;
            const zoomFactor = zoomIn ? Math.pow(step, mag) : Math.pow(1 / step, mag);
            const newZoom = Math.max(0.1, Math.min(15.0, this.zoom * zoomFactor));

            const rect = canvasContainer.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;

            this.panX = this.panX - mouseX * (newZoom / this.zoom - 1);
            this.panY = this.panY - mouseY * (newZoom / this.zoom - 1);
            this.zoom = newZoom;

            canvasContainer.style.transformOrigin = '0 0';
            canvasContainer.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
        }, { passive: false });

        container.addEventListener('mousedown', (e) => {
            if (e.button === 1 || (e.button === 0 && this.isSpacePressed)) {
                e.preventDefault();
                this.isPanning = true;
                this.startPanX = e.clientX - this.panX;
                this.startPanY = e.clientY - this.panY;
                this.canvas.style.cursor = 'grabbing';
                return;
            }

            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;
            if (!this.guardFrameReady('edit')) return;

            if (this.annotator && this.annotator.onMouseDown) {
                const pt = this.getCanvasPoint(e);
                this.annotator.onMouseDown(pt, e);
            }
        });

        window.addEventListener('mousemove', (e) => {
            if (this.isPanning) {
                this.panX += e.movementX;
                this.panY += e.movementY;
                const canvasContainer = document.getElementById('canvas-container');
                canvasContainer.style.transformOrigin = '0 0';
                canvasContainer.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
                return;
            }

            const pt = this.getCanvasPoint(e);
            // Crosshair only exists inside the canvas: moving outside clears
            // it with one render, further outside moves must not full-render
            // on every mousemove (annotator drag tracking still gets pt).
            const insideCanvas = pt.x >= 0 && pt.y >= 0
                && pt.x <= this.canvas.width && pt.y <= this.canvas.height;
            const hadMousePos = this.currentMousePos !== null;
            this.currentMousePos = insideCanvas ? pt : null;
            if (this.crosshairEnabled() && (insideCanvas || hadMousePos)) {
                this.render();
            }

            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;
            if (!this.isFrameReady()) return;

            if (this.annotator && this.annotator.onMouseMove) {
                this.annotator.onMouseMove(pt, e);
            }
        });

        window.addEventListener('mouseup', (e) => {
            if (this.isPanning) {
                this.isPanning = false;
                if (this.isSpacePressed) this.canvas.style.cursor = 'grab';
                else this._restoreCursorAfterPan();
                return;
            }

            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;
            if (!this.isFrameReady()) {
                // The frame became unloaded mid-drag (e.g. 409 reload): the
                // gated mouseup must still end the drag, or it revives as a
                // button-less drag once the frame loads again. Cancel rather
                // than onMouseUp so nothing commits against the stale canvas.
                this._cancelAnnotatorInteraction(false);
                return;
            }

            if (this.annotator && this.annotator.onMouseUp) {
                const pt = this.getCanvasPoint(e);
                this.annotator.onMouseUp(pt, e);
            }
        });

        container.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;
            if (!this.guardFrameReady('edit')) return;
            if (this.annotator && this.annotator.onContextMenu) {
                const pt = this.getCanvasPoint(e);
                this.annotator.onContextMenu(pt, e);
            }
        });

        container.addEventListener('mouseleave', () => {
            this.currentMousePos = null;
            if (this.annotator && typeof this.annotator.clearHover === 'function') {
                try { this.annotator.clearHover(); } catch (_e) {}
            }
            this.render();
        });
    }


    // Cancel in-progress annotator state (drag / drawing / hover) so it
    // cannot land on a reloaded or different frame. Annotators without
    // cancelCurrent get their known interaction fields cleared directly.
    _cancelAnnotatorInteraction(clearSelection = true) {
        if (this.annotator) {
            const a = this.annotator;
            try { if (typeof a.cancelCurrent === 'function') a.cancelCurrent(); } catch (_e) {}
            try { if (typeof a.clearHover === 'function') a.clearHover(); } catch (_e) {}
            ['currentPolygonPoints','currentHolePoints','polygonPoints','polylinePoints','pointsBuffer','holePoints','brushStrokePoints'].forEach(k => { if (Array.isArray(a[k])) a[k] = []; });
            if ('paintTool' in a) a.paintTool = null;
            if ('holeTargetId' in a) a.holeTargetId = null;
            if ('paintTargetId' in a) a.paintTargetId = null;
            ['isDrawing','isDrawingNew','isInteracting','isDragging','isPainting','isPlacingNewInstance','isFreeformAdding'].forEach(k => { if (k in a) a[k] = false; });
            ['dragState','startPoint','activeNewInstance','brushStroke'].forEach(k => { if (k in a) a[k] = null; });
        }
        if (clearSelection) this.selectedObjectId = null;
    }

    screenToCanvasPx(screenPx) {
        const clientW = (this.image && this.image.clientWidth) ? this.image.clientWidth : ((this.canvas && this.canvas.getBoundingClientRect().width) / (this.zoom || 1)) || 1;
        const naturalW = (this.image && this.image.naturalWidth) ? this.image.naturalWidth : (this.canvas ? this.canvas.width : 1) || 1;
        const screenRatio = (clientW * (this.zoom || 1.0)) / naturalW;
        return Math.max(0.5, screenPx / Math.max(0.001, screenRatio));
    }

    // Short alias used by annotators: screen px -> canvas (original image) px.
    px(screenPx) {
        return this.screenToCanvasPx(screenPx);
    }

    crosshairEnabled() {
        if (typeof window !== 'undefined' && window.isCrosshairEnabled !== undefined) {
            return Boolean(window.isCrosshairEnabled);
        }
        return Boolean(this.showCrosshair);
    }

    isFrameReady(frameNum = this.currentFrame) {
        const st = this._getFrameState(frameNum);
        return Boolean(st.loaded && st.version != null && this._canvasFrame === frameNum);
    }

    // Gate for edit entry points while a frame is still loading: editing the
    // empty baseline and replaying it whole-frame would wipe server objects.
    guardFrameReady(actionLabel = 'edit') {
        if (this.isFrameReady()) return true;
        this._toastThrottled(`frame_not_loaded_edit:${this.currentFrame}`,
            `Frame #${this.currentFrame} is still loading; wait for it to load before you ${actionLabel}.`, 3000);
        return false;
    }

    // Optional annotator interface: restoreCursor() may return a cursor
    // string, or true if it set the cursor itself. Without it, fall back to
    // crosshair for drawing tools and default otherwise.
    _restoreCursorAfterPan() {
        const a = this.annotator;
        if (a && typeof a.restoreCursor === 'function') {
            try {
                const r = a.restoreCursor();
                if (typeof r === 'string' && r) { this.canvas.style.cursor = r; return; }
                if (r === true) return;
            } catch (_e) {}
        }
        const tool = a ? (a.currentTool || a.tool || a.activeTool) : null;
        this.canvas.style.cursor = (tool && tool !== 'select') ? 'crosshair' : 'default';
    }

    // Shared info capsule (DS-G01 dragging/drawing): dark pill, mono text.
    // x/y are the desired top-left in canvas coordinates; the pill is
    // clamped inside the canvas. Returns {x, y, width, height} drawn.
    drawInfoCapsule(ctx, x, y, text) {
        const c = ctx || this.ctx;
        const fontPx = this.screenToCanvasPx(11);
        const padX = this.screenToCanvasPx(5);
        const padY = this.screenToCanvasPx(2);
        c.save();
        c.font = `600 ${fontPx}px 'JetBrains Mono', monospace`;
        const w = c.measureText(String(text)).width + padX * 2;
        const h = fontPx + padY * 2;
        const maxX = Math.max(0, this.canvas.width - w);
        const maxY = Math.max(0, this.canvas.height - h);
        const cx = Math.max(0, Math.min(x, maxX));
        const cy = Math.max(0, Math.min(y, maxY));
        c.fillStyle = 'rgba(9, 9, 11, 0.85)';
        c.fillRect(cx, cy, w, h);
        c.fillStyle = '#F1F5F9';
        c.textBaseline = 'middle';
        c.fillText(String(text), cx + padX, cy + h / 2);
        c.restore();
        return { x: cx, y: cy, width: w, height: h };
    }

    getCanvasPoint(e) {
        const rect = this.canvas.getBoundingClientRect();
        const scaleX = this.canvas.width / rect.width;
        const scaleY = this.canvas.height / rect.height;

        return {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY
        };
    }


    // Deterministic 12-color class palette (DS-T06) when no configured color.
    classColorFor(label) {
        const configured = (window.currentSettings && window.currentSettings.class_colors) || {};
        if (label && configured[label]) return configured[label];
        const palette = ['#38BDF8','#34D399','#FBBF24','#F472B6','#A78BFA','#FB923C','#2DD4BF','#60A5FA','#A3E635','#F87171','#E879F9','#FACC15'];
        let h = 0; const str = String(label || '');
        for (let i = 0; i < str.length; i++) h = ((h << 5) - h + str.charCodeAt(i)) | 0;
        return palette[Math.abs(h) % 12];
    }

    labelVisible(isHovered, isSelected) {
        if (this.labelDisplayMode === 'never') return false;
        if (this.labelDisplayMode === 'always') return true;
        return Boolean(isHovered || isSelected);
    }

    colorWithAlpha(color, alpha) {
        const a = Math.max(0, Math.min(1, alpha));
        if (typeof color === 'string') {
            const hex = color.match(/^#([0-9a-f]{6})$/i);
            if (hex) {
                const n = parseInt(hex[1], 16);
                return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
            }
            const rgb = color.match(/^rgba?\(([^)]+)\)$/i);
            if (rgb) {
                const parts = rgb[1].split(',').map(v => v.trim());
                return `rgba(${parts[0]}, ${parts[1]}, ${parts[2]}, ${a})`;
            }
        }
        return color;
    }

    fillAlphaForState(state, factor) {
        const alpha = (this.maskOpacity !== undefined && this.maskOpacity !== null) ? this.maskOpacity : 0.35;
        if (factor !== undefined) return Math.max(0, Math.min(0.85, alpha * factor));
        if (state === 'selected') return Math.min(0.60, alpha + 0.12);
        if (state === 'hover') return Math.min(0.50, alpha + 0.06);
        return alpha * 0.45;
    }

    labelTextFor(obj, fallback) {
        let text = (obj && obj.label) || fallback || 'object';
        if (obj && obj.occluded) text += ' [OCC]';
        return text;
    }

    // Save five-state badge + global dirty flag (DS-S03 / BUG-08).
    _syncSaveBadge() {
        let anyDirty = false;
        let worst = 'clean';
        const rank = { clean: 0, dirty: 1, queued: 2, saving: 2, failed: 3, conflict: 4 };
        if (this._frameStates) {
            this._frameStates.forEach(st => {
                let state = st.status || 'clean';
                if (st.conflictSnapshot) state = 'conflict';
                if (state !== 'clean') anyDirty = true;
                if ((rank[state] || 0) > (rank[worst] || 0)) worst = state;
            });
        }
        const cur = this._getFrameState(this.currentFrame);
        const baselineJson = (cur.lastSavedJson !== undefined) ? cur.lastSavedJson : this._loadedAnnotationsJson;
        const memDirty = Boolean(cur.loaded && baselineJson &&
            this._canvasFrame === this.currentFrame &&
            !this._annotationsEqualToJson(baselineJson));
        if (memDirty) { anyDirty = true; if (worst === 'clean') worst = 'dirty'; }
        if (!cur.loaded && worst === 'clean') worst = 'loading';
        window.__z2yDirty = anyDirty;
        const badge = document.getElementById('save-state-badge');
        if (!badge) return;
        const ver = cur.version || this.currentVersion;
        const map = {
            clean: ['badge-success', 'Saved' + (ver ? ' v' + ver : '')],
            dirty: ['badge-warning', 'Unsaved'],
            queued: ['badge-info', 'Saving...'],
            saving: ['badge-info', 'Saving...'],
            failed: ['badge-danger', 'Save Failed'],
            conflict: ['badge-danger', 'Conflict' + (ver ? ' v' + ver : '')],
            loading: ['badge-secondary', 'Loading...']
        };
        const m = map[worst] || map.clean;
        const cls = 'badge ' + m[0] + ' ml-2';
        if (badge.className !== cls) badge.className = cls;
        if (badge.textContent !== m[1]) badge.textContent = m[1];
        const saveBtn = document.getElementById('save-bboxes');
        if (saveBtn) {
            saveBtn.disabled = (worst === 'saving' || worst === 'queued');
            saveBtn.classList.toggle('btn-danger', worst === 'failed' || worst === 'conflict');
            saveBtn.classList.toggle('btn-primary', !(worst === 'failed' || worst === 'conflict'));
            const label = (worst === 'failed' || worst === 'conflict') ? 'Retry Save' : 'Save Changes';
            const html = ((worst === 'saving' || worst === 'queued') ? '<span class="spinner-border spinner-border-sm mr-1"></span>' : (worst === 'dirty' ? '<span aria-hidden="true" style="display:inline-block;width:6px;height:6px;border-radius:50%;background:currentColor;margin-right:6px;"></span>' : '<i class="bi bi-save"></i> ')) + '<span class="qa-toolbar-label">' + label + '</span>';
            saveBtn.setAttribute('aria-label', label);
            if (saveBtn.innerHTML !== html) saveBtn.innerHTML = html;
        }
    }

    loadFrame(frameNumber, imageUrl) {
        this._loadSeq += 1;
        if (typeof window !== 'undefined') {
            window.hoveredSuggestionIndex = -1;
            window.hoveredPreviewIndex = -1;
        }
        const prevFrame = this.currentFrame;
        if (prevFrame !== undefined && prevFrame !== null && this._canvasFrame === prevFrame) {
            const prevSt = this._getFrameState(prevFrame);
            if (prevSt.status === 'failed' && prevSt.dirtySnapshot) {
                const curStr = JSON.stringify(this.annotations);
                if (curStr !== prevSt.dirtySnapshot.annotationsJson) {
                    prevSt.dirtySnapshot.fromConflictResolution = false;
                }
                prevSt.editGen += 1;
                prevSt.dirtySnapshot.annotationsJson = curStr;
                prevSt.dirtySnapshot.editGen = prevSt.editGen;
            }
        }
        // Cancel in-progress annotator state BEFORE switching frames:
        // cancel may flush a save (e.g. pose freeform emptied by cancel),
        // and that save must land on the frame the geometry belongs to,
        // not the frame being switched to.
        this._cancelAnnotatorInteraction(true);
        this.currentFrame = frameNumber;
        this._syncSaveBadge();
        this.selectedObjectId = null;
        this.history = [];
        this.historyIndex = -1;
        const st = this._getFrameState(frameNumber);
        if ((st.status === 'saving' || st.status === 'queued' || st.status === 'failed' || st.status === 'conflict') && st.dirtySnapshot) {
            try {
                this.annotations = JSON.parse(st.dirtySnapshot.annotationsJson);
                if (!this.annotations.objects) this.annotations.objects = [];
                if (!this.annotations.classifications) this.annotations.classifications = [];
            } catch (_e) {
                this.annotations = { objects: [], classifications: [] };
            }
            this._canvasFrame = frameNumber;
            this.history = [JSON.parse(JSON.stringify(this.annotations))];
            this.historyIndex = 0;
            this.updateSidebarList();
            this.render();
        } else {
            st.loaded = false;
            this._canvasFrame = null;
            this.annotations = { objects: [], classifications: [] };
            st._notLoadedBaselineJson = JSON.stringify(this.annotations);
            this.updateSidebarList();
            this.render();
        }
        this._updateConflictUI();
        this._syncSaveBadge();
        this.fetchAnnotations();
    }

    _updateConflictUI() {
        if (typeof document === 'undefined' || !document.getElementById) return;
        const banner = document.getElementById('conflict-recovery-banner');
        if (!banner || !banner.style) return;
        const cs = this.getConflictSnapshot(this.currentFrame);
        if (cs) {
            banner.style.display = 'flex';
            const textEl = document.getElementById('conflict-recovery-text');
            if (textEl) {
                const histCount = Array.isArray(cs.previousMines) ? cs.previousMines.length : 0;
                const droppedNote = cs.droppedPreviousMines > 0 ? ` (${cs.droppedPreviousMines} oldest dropped, history capped at 10)` : '';
                const histNote = (histCount > 0 ? ` (+${histCount} older)` : '') + droppedNote;
                textEl.textContent = `Conflict on Frame #${this.currentFrame}: modified by ${cs.lastModifiedBy || 'another user'} (v${cs.serverVersion || '?'}). Your edits are preserved${histNote}.`;
            }
            const histSel = document.getElementById('conflict-history-select');
            if (histSel && histSel.style) {
                const hist = Array.isArray(cs.previousMines) ? cs.previousMines : [];
                if (hist.length > 0) {
                    // Preserve the user's selection across re-renders of the SAME
                    // conflict; a different conflict starts from Latest.
                    const prevSel = (this._conflictSelCs === cs) ? histSel.value : '';
                    this._conflictSelCs = cs;
                    histSel.style.display = 'inline-block';
                    histSel.innerHTML = '';
                    const latestOpt = document.createElement('option');
                    latestOpt.value = '';
                    latestOpt.textContent = `Latest conflict`;
                    histSel.appendChild(latestOpt);
                    hist.forEach((item, idx) => {
                        const opt = document.createElement('option');
                        opt.value = String(idx);
                        opt.textContent = `Older #${idx + 1} (v${item.serverVersion || '?'})`;
                        histSel.appendChild(opt);
                    });
                    const prevIdx = (prevSel === '' || prevSel === null || prevSel === undefined) ? NaN : Number(prevSel);
                    histSel.value = (Number.isInteger(prevIdx) && prevIdx >= 0 && prevIdx < hist.length) ? String(prevIdx) : '';
                } else {
                    // No history: hide AND clear, so a stale value from a previous
                    // conflict cannot turn Restore into a dead button.
                    histSel.style.display = 'none';
                    histSel.innerHTML = '';
                    histSel.value = '';
                    this._conflictSelCs = null;
                }
            }
        } else {
            banner.style.display = 'none';
            const histSel = document.getElementById('conflict-history-select');
            if (histSel && histSel.style) {
                histSel.style.display = 'none';
                histSel.innerHTML = '';
                histSel.value = '';
            }
            this._conflictSelCs = null;
        }
    }

    _getFrameState(frameNum) {
        if (!this._frameStates) this._frameStates = new Map();
        if (!this._frameStates.has(frameNum)) {
            const hasKnownVersion = Boolean(this._frameVersions && this._frameVersions.has(frameNum));
            const knownVer = hasKnownVersion
                ? this._frameVersions.get(frameNum)
                : (frameNum === this.currentFrame ? this.currentVersion : undefined);
            this._frameStates.set(frameNum, {
                version: knownVer,
                loaded: hasKnownVersion,
                editGen: 0,
                savedGen: 0,
                dirtySnapshot: null,
                status: 'clean', // clean | queued | saving | failed | conflict
                lastError: null,
                conflictSnapshot: null
            });
        }
        return this._frameStates.get(frameNum);
    }

    hasConflict(frameNum = this.currentFrame) {
        return Boolean(this._getFrameState(frameNum).conflictSnapshot);
    }

    getConflictSnapshot(frameNum = this.currentFrame) {
        return this._getFrameState(frameNum).conflictSnapshot || null;
    }

    // Same toast for the same frame/reason at most once per window:
    // repeated deduped/blocked saves must not spam the user.
    _toastThrottled(key, message, duration = 3500) {
        if (typeof window.showToast !== 'function') return;
        if (!this._toastThrottle) this._toastThrottle = new Map();
        const now = Date.now();
        const last = this._toastThrottle.get(key) || 0;
        if (now - last < 4000) return;
        this._toastThrottle.set(key, now);
        window.showToast(message, duration);
    }

    // Semantic equality of annotation payloads: key order and volatile
    // server fields (_version etc.) must not make an edit that equals
    // the server copy look like an unsaved local edit.
    _annotationsEqualToJson(jsonText) {
        const canonical = (v) => {
            if (Array.isArray(v)) return '[' + v.map(canonical).join(',') + ']';
            if (v && typeof v === 'object') {
                const keys = Object.keys(v).filter(k =>
                    k !== '_version' && k !== '_last_modified_by' &&
                    k !== '_updated_at_ms').sort();
                return '{' + keys.map(k =>
                    JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}';
            }
            return JSON.stringify(v);
        };
        try {
            return canonical(JSON.parse(jsonText)) === canonical(this.annotations);
        } catch (_e) {
            return JSON.stringify(this.annotations) === jsonText;
        }
    }

    dismissConflict(frameNum = this.currentFrame) {
        const st = this._getFrameState(frameNum);
        const hasNewerUserEdit = Boolean(
            st.dirtySnapshot && !st.dirtySnapshot.fromConflictResolution &&
            (st.status === 'saving' || st.status === 'queued' || st.status === 'failed')
        );
        if (hasNewerUserEdit) {
            // Only clear the older conflict snapshot; do NOT swallow the newer user edit
            st.conflictSnapshot = null;
            if (this._conflictSaves) this._conflictSaves.delete(frameNum);
            this._updateConflictUI();
            this._syncSaveBadge();
            return;
        }
        const hadInFlightRestore = Boolean(
            st.status === 'saving' && st.dirtySnapshot && st.dirtySnapshot.fromConflictResolution
        );
        if (!st.conflictSnapshot && !hadInFlightRestore && st.status === 'clean') {
            return;
        }
        const dismissBaselineJson = (st.lastSavedJson !== undefined) ? st.lastSavedJson : this._loadedAnnotationsJson;
        const hasUnsavedInMemoryEdit = Boolean(
            !hadInFlightRestore && !st.dirtySnapshot &&
            frameNum === this.currentFrame && st.loaded && dismissBaselineJson &&
            !this._annotationsEqualToJson(dismissBaselineJson)
        );
        if (hasUnsavedInMemoryEdit) {
            st.conflictSnapshot = null;
            if (this._conflictSaves) this._conflictSaves.delete(frameNum);
            this._updateConflictUI();
            if (st.status === 'conflict') st.status = 'failed';
            this._syncSaveBadge();
            if (typeof window.showToast === 'function') {
                window.showToast(`Cleared conflict banner while preserving unsaved local edits on Frame #${frameNum}.`, 3500);
            }
            return;
        }
        if (this._saveAbortControllers && this._saveAbortControllers.has(frameNum)) {
            try {
                this._saveAbortControllers.get(frameNum).abort();
            } catch (_e) {}
            this._saveAbortControllers.delete(frameNum);
        }
        st.editGen += 1;
        st.dismissedGen = st.editGen;
        st._preDismissVersion = st.version || this.currentVersion || 1;
        if (frameNum === this.currentFrame) {
            st._notLoadedBaselineJson = JSON.stringify(this.annotations);
        }
        st.conflictSnapshot = null;
        st._conflictAckFor = null;
        st._conflictDeclinedFor = null;
        st.dirtySnapshot = null;
        // Keep Server also discards any edit blocked before the dismiss;
        // edits made after it stash anew and still replay.
        st.blockedEditJson = null;
        st.lastError = null;
        st.status = 'clean';
        st.loaded = false;
        if (frameNum === this.currentFrame) {
            this._canvasFrame = null;
        }
        if (this._saveQueue) this._saveQueue.delete(frameNum);
        if (this._pendingSaves) this._pendingSaves.delete(frameNum);
        if (this._failedSaves) this._failedSaves.delete(frameNum);
        if (this._conflictSaves) this._conflictSaves.delete(frameNum);
        this._updateConflictUI();
        this._syncSaveBadge();
        if (hadInFlightRestore && typeof window.showToast === 'function') {
            window.showToast(`⚠️ Keep Server requested: aborting restore and reloading server version.`, 3500);
        }
        if (frameNum === this.currentFrame && typeof this.fetchAnnotations === 'function') {
            this.fetchAnnotations();
        }
    }

    getConflictHistory(frameNum = this.currentFrame) {
        const cs = this.getConflictSnapshot(frameNum);
        return (cs && Array.isArray(cs.previousMines)) ? cs.previousMines.slice() : [];
    }

    async restoreConflictEdits(frameNum = this.currentFrame, historyIndex = null) {
        const st = this._getFrameState(frameNum);
        const cs = st.conflictSnapshot;
        if (!cs) {
            return { success: false, reason: 'no_conflict' };
        }
        const isFailedRestore = (st.status === 'failed' && st.dirtySnapshot && st.dirtySnapshot.fromConflictResolution);
        const hasNewerCanvasAfterFailedRestore = Boolean(
            isFailedRestore && st.dirtySnapshot && (
                st.editGen > st.dirtySnapshot.editGen ||
                // Direct canvas edit after the failed restore, never saved:
                // canvas diverged from the failed snapshot, do not swallow it.
                (frameNum === this.currentFrame && this._canvasFrame === frameNum &&
                 JSON.stringify(this.annotations) !== st.dirtySnapshot.annotationsJson)
            )
        );
        if (st.status === 'saving' || st.status === 'queued' || (st.status === 'failed' && (!isFailedRestore || hasNewerCanvasAfterFailedRestore))) {
            if (typeof window.showToast === 'function') {
                window.showToast(`⚠️ Newer edit is pending or failed on Frame #${frameNum}; resolve it before restoring conflict snapshot.`, 4000);
            }
            return { success: false, blocked: true, reason: 'newer_edit_pending' };
        }
        let targetSnap = cs;
        if (historyIndex !== null && historyIndex !== undefined && historyIndex !== '') {
            const idxNum = historyIndex; // strict: only an integer number (UI parseInt()s the select value)
            if (!Number.isInteger(idxNum) || !Array.isArray(cs.previousMines) || idxNum < 0 || idxNum >= cs.previousMines.length) {
                if (typeof window.showToast === 'function') {
                    window.showToast(`⚠️ Invalid older-conflict selection on Frame #${frameNum}; pick "Latest conflict" or a listed older version, then Restore again.`, 4000);
                }
                this._updateConflictUI();
                return { success: false, reason: 'invalid_history_index' };
            }
            targetSnap = cs.previousMines[idxNum];
        }
        let parsed = null;
        try {
            parsed = JSON.parse(targetSnap.annotationsJson);
        } catch (_e) {
            return { success: false, reason: 'invalid_snapshot' };
        }
        if (frameNum === this.currentFrame) {
            this.annotations = parsed;
            if (!this.annotations.objects) this.annotations.objects = [];
            if (!this.annotations.classifications) this.annotations.classifications = [];
            this._canvasFrame = frameNum;
            this.updateSidebarList();
            this.render();
        }
        st.loaded = true;
        if (cs.serverVersion && (!st.version || st.version < cs.serverVersion)) {
            st.version = cs.serverVersion;
        }
        st.editGen += 1;
        const snapshot = {
            frameNumber: frameNum,
            annotationsJson: targetSnap.annotationsJson,
            editGen: st.editGen,
            expectedVersion: st.version ?? this.currentVersion,
            fromConflictResolution: true,
            // Restoring one preserved edit discards all the others
            // (latest + older history minus the one being restored).
            discardedConflictCount: Array.isArray(cs.previousMines) ? cs.previousMines.length : 0
        };
        st.dirtySnapshot = snapshot;
        st.status = 'queued';
        this._syncSaveBadge();
        st.lastError = null;
        if (!this._saveQueue) this._saveQueue = new Set();
        if (!this._pendingSaves) this._pendingSaves = new Map();
        if (this._failedSaves) this._failedSaves.delete(frameNum);
        this._pendingSaves.set(frameNum, snapshot);
        this._saveQueue.add(frameNum);
        if (this._isSaving && this._savePumpPromise) {
            return this._savePumpPromise;
        }
        this._savePumpPromise = this._pumpSaveQueue();
        this._savePromise = this._savePumpPromise;
        return this._savePumpPromise;
    }

    async fetchAnnotations() {
        const reqFrame = this.currentFrame;
        const reqSeq = ++this._fetchSeq;
        const st = this._getFrameState(reqFrame);
        // A hung load must not gate edits forever: abort after 30s and
        // land in the normal load-failed path, from which pressing
        // Save (retryFailedSaves) or switching frames retries the
        // load. A newer fetch supersedes and aborts the previous one.
        const fetchDeadline = Date.now() + 30000;
        let fetchTimedOut = false;
        let fetchTimeoutId = null;
        const fetchController = (typeof AbortController !== 'undefined')
            ? new AbortController() : null;
        if (this._fetchAbortController) {
            try { this._fetchAbortController.abort(); } catch (_e) {}
        }
        this._fetchAbortController = fetchController;
        if (fetchController) {
            fetchTimeoutId = setTimeout(() => {
                fetchTimedOut = true;
                try { fetchController.abort(); } catch (_e) {}
            }, 30000);
        }
        let resolveFetchInFlight = null;
        this._fetchInFlight = {
            frame: reqFrame,
            seq: reqSeq,
            promise: new Promise(resolve => { resolveFetchInFlight = resolve; })
        };
        const clearFetchTimer = () => {
            if (fetchTimeoutId) clearTimeout(fetchTimeoutId);
            fetchTimeoutId = null;
            if (this._fetchAbortController === fetchController) {
                this._fetchAbortController = null;
            }
            if (this._fetchInFlight && this._fetchInFlight.seq === reqSeq) {
                this._fetchInFlight = null;
            }
            if (resolveFetchInFlight) {
                const resolve = resolveFetchInFlight;
                resolveFetchInFlight = null;
                resolve();
            }
        };
        const startGen = st.editGen;
        const startAnnotationsJson = JSON.stringify(this.annotations);
        if (!st.loaded && st._notLoadedBaselineJson === undefined) {
            st._notLoadedBaselineJson = startAnnotationsJson;
        }
        const isDismissRefetch = Boolean(st.dismissedGen && st.dismissedGen === startGen && st.status === 'clean' && !st.conflictSnapshot);
        // Wait for any in-flight or queued save targeting reqFrame so we never fetch stale server state.
        // Bounded by the same 30s deadline: a save queue that never
        // drains must not block the load (and the edit gate) forever.
        while ((st.status === 'queued' || st.status === 'saving') && (this._savePumpPromise || this._savePromise)) {
            const waitedPump = await this._awaitSaveWithDeadline(
                this._savePumpPromise || this._savePromise, fetchDeadline);
            if (waitedPump.timedOut) {
                clearFetchTimer();
                if (reqSeq === this._fetchSeq && reqFrame === this.currentFrame
                    && typeof window.showToast === 'function') {
                    window.showToast(`❌ Loading Frame #${reqFrame} timed out after 30s waiting for saves; press Save to retry loading this frame.`, 4500);
                }
                return { success: false, timeout: true, reason: 'load_timeout' };
            }
            if (reqSeq !== this._fetchSeq || reqFrame !== this.currentFrame) {
                clearFetchTimer();
                return;
            }
        }
        // If user edited this frame while we were waiting, never overwrite their newer local state
        if (st.editGen !== startGen) {
            clearFetchTimer();
            return;
        }
        // If the most recent save for this frame failed, keep local unsaved annotations instead of clobbering them
        if (st.status === 'failed' && st.dirtySnapshot) {
            if (this._canvasFrame !== reqFrame) {
                try {
                    this.annotations = JSON.parse(st.dirtySnapshot.annotationsJson);
                    if (!this.annotations.objects) this.annotations.objects = [];
                    if (!this.annotations.classifications) this.annotations.classifications = [];
                } catch (_e) {}
                this._canvasFrame = reqFrame;
            }
            this.updateSidebarList();
            this.render();
            if (typeof window.showToast === 'function') {
                window.showToast(`⚠️ Showing unsaved local edits for Frame #${reqFrame} (last save failed)`, 4000);
            }
            clearFetchTimer();
            return;
        }
        const fetchOpts = {};
        if (fetchController) fetchOpts.signal = fetchController.signal;
        return fetch(`/getFrameAnnotations?video_uuid=${this.videoUuid}&frame_number=${reqFrame}`, fetchOpts)
            .then(async res => {
                let data = null;
                let parseErr = null;
                try { data = await res.json(); } catch (e) { parseErr = e; }
                const validObj = Boolean(data && typeof data === 'object' && !Array.isArray(data));
                if (!res.ok || parseErr || !validObj || data.success !== true || !Number.isInteger(data.version) || data.version < 1) {
                    const msg = (validObj && data.message) ? data.message : (parseErr ? `Invalid JSON response (HTTP ${res.status})` : `HTTP ${res.status}`);
                    const err = new Error(msg);
                    err.status = res.status;
                    throw err;
                }
                return data;
            })
            .then(data => {
                if (reqSeq !== this._fetchSeq || reqFrame !== this.currentFrame) {
                    return; // Stale response from a previous frame; ignore
                }
                const hasInFlightMemEdit = (st.loaded || isDismissRefetch) && JSON.stringify(this.annotations) !== startAnnotationsJson;
                if (st.editGen !== startGen || st.dirtySnapshot !== null || hasInFlightMemEdit) {
                    if (isDismissRefetch || !st.loaded) {
                        st.loaded = true;
                        if (reqFrame === this.currentFrame) {
                            this._canvasFrame = reqFrame;
                        }
                        const safeVer = (st._preDismissVersion != null)
                            ? st._preDismissVersion
                            : (st.version || this.currentVersion || 1);
                        st.version = safeVer;
                        this.currentVersion = safeVer;
                        this._frameVersions.set(reqFrame, safeVer);
                        if (!st.dirtySnapshot) {
                            st.dirtySnapshot = {
                                frameNumber: reqFrame,
                                annotationsJson: JSON.stringify(this.annotations),
                                editGen: st.editGen,
                                expectedVersion: safeVer,
                                fromConflictResolution: false
                            };
                            st.status = 'failed';
                        this._syncSaveBadge();
                        }
                    }
                    st.blockedEditJson = null; // preserved via canvas/dirtySnapshot above
                    if (isDismissRefetch && typeof window.showToast === 'function') {
                        window.showToast(`⚠️ Frame #${reqFrame}: your edit during Keep Server reload is kept on canvas but not saved; press save to store it manually.`, 5000);
                    }
                    return; // User edited this frame while GET was in flight; preserve local edits
                }
                if (data.annotations === undefined || data.annotations === null) {
                    throw new Error('Missing annotations payload from server');
                }
                let parsedAnn = null;
                if (typeof data.annotations === 'string') {
                    parsedAnn = JSON.parse(data.annotations);
                } else {
                    parsedAnn = data.annotations;
                }
                if (!parsedAnn || typeof parsedAnn !== 'object' || Array.isArray(parsedAnn)) {
                    throw new Error('Invalid annotations payload shape from server');
                }
                if (!Array.isArray(parsedAnn.objects) || !Array.isArray(parsedAnn.classifications)) {
                    throw new Error('Invalid annotations payload: objects and classifications arrays required');
                }
                if (parsedAnn.objects.some(o => !o || typeof o !== 'object' || Array.isArray(o))) {
                    throw new Error('Invalid annotations payload: every object must be a plain object');
                }
                if (parsedAnn.classifications.some(c => typeof c !== 'string' || !c.trim())) {
                    throw new Error('Invalid annotations payload: every classification must be a non-empty string');
                }
                const serverJson = JSON.stringify(parsedAnn);
                // An edit made against the not-yet-loaded baseline must never
                // replace the whole frame (it would wipe server objects it
                // never saw). Discard it and say so; edit entries are gated
                // while loading, so this is only a safety net.
                let discardedBlockedEdit = Boolean(st.blockedEditJson);
                if (!discardedBlockedEdit && !isDismissRefetch) {
                    const canvasJson = JSON.stringify(this.annotations);
                    if (canvasJson !== startAnnotationsJson && canvasJson !== serverJson) {
                        discardedBlockedEdit = true;
                    }
                }
                st.blockedEditJson = null;
                this.annotations = parsedAnn;
                this.currentVersion = data.version || (data.annotations && data.annotations._version) || 1;
                st.version = this.currentVersion;
                st.loaded = true;
                this._canvasFrame = reqFrame;
                st.status = st.conflictSnapshot ? 'conflict' : 'clean';
                this._frameVersions.set(reqFrame, this.currentVersion);
                this._updateConflictUI();
                if (this.annotations && this.annotations.is_ambiguous) {
                    this.annotations.is_ambiguous = false;
                    const savePromise = this.saveAnnotations(false);
                    if (savePromise && typeof savePromise.then === 'function') {
                        savePromise.then(() => {
                            if (typeof window.updateAmbiguousCountBadge === 'function') {
                                window.updateAmbiguousCountBadge();
                            }
                        });
                    } else {
                        if (typeof window.updateAmbiguousCountBadge === 'function') {
                            window.updateAmbiguousCountBadge();
                        }
                    }
                    if (typeof window.showToast === 'function') {
                        window.showToast(`✅ Frame #${this.currentFrame} disambiguation review completed`, 2000);
                    }
                }
                // Reset history stack for this frame
                this._loadedAnnotationsJson = JSON.stringify(this.annotations);
                st.lastSavedJson = this._loadedAnnotationsJson;
                this.history = [JSON.parse(JSON.stringify(this.annotations))];
                this.historyIndex = 0;

                this.updateSidebarList();
                this.render();
                if (discardedBlockedEdit && typeof window.showToast === 'function') {
                    window.showToast(`Frame #${reqFrame} loaded from the server; an edit made while it was loading was discarded to avoid overwriting saved objects. Please re-apply it.`, 5000);
                }
            })
            .catch(err => {
                if (reqSeq !== this._fetchSeq || reqFrame !== this.currentFrame) {
                    return;
                }
                const hasInFlightMemEdit = (st.loaded || isDismissRefetch) && JSON.stringify(this.annotations) !== startAnnotationsJson;
                if (st.editGen !== startGen || st.dirtySnapshot !== null || hasInFlightMemEdit) {
                    if (isDismissRefetch || !st.loaded) {
                        st.loaded = true;
                        if (reqFrame === this.currentFrame) {
                            this._canvasFrame = reqFrame;
                        }
                        st.version = st.version || st._preDismissVersion || this.currentVersion || 1;
                        this.currentVersion = st.version;
                        this._frameVersions.set(reqFrame, st.version);
                        if (!st.dirtySnapshot) {
                            st.dirtySnapshot = {
                                frameNumber: reqFrame,
                                annotationsJson: JSON.stringify(this.annotations),
                                editGen: st.editGen,
                                expectedVersion: st.version,
                                fromConflictResolution: false
                            };
                            st.status = 'failed';
                        this._syncSaveBadge();
                        }
                    }
                    st.blockedEditJson = null; // preserved via canvas/dirtySnapshot above
                    if (typeof window.showToast === 'function') {
                        window.showToast(fetchTimedOut
                            ? `⚠️ Refresh of Frame #${reqFrame} timed out after 30s; keeping unsaved local edits. Press Save to retry loading.`
                            : `⚠️ Refresh failed for Frame #${reqFrame}; keeping unsaved local edits.`, 3500);
                    }
                    return; // Never wipe local edits because an earlier GET failed
                }
                console.error('[AnnotationCore] Failed to load annotations:', err);
                st.loaded = false;
                // Edit made while loading (blocked save or direct): keep it on
                // canvas and stashed for replay once a retry load succeeds.
                const canvasJson = JSON.stringify(this.annotations);
                if (!st.blockedEditJson && canvasJson !== startAnnotationsJson &&
                    canvasJson !== st._notLoadedBaselineJson) {
                    st.blockedEditJson = canvasJson;
                }
                if (st.blockedEditJson) {
                    try {
                        this.annotations = JSON.parse(st.blockedEditJson);
                        if (!this.annotations.objects) this.annotations.objects = [];
                        if (!this.annotations.classifications) this.annotations.classifications = [];
                    } catch (_e) {
                        this.annotations = { objects: [], classifications: [] };
                    }
                    this.history = [JSON.parse(JSON.stringify(this.annotations))];
                    this.historyIndex = 0;
                    this.updateSidebarList();
                    this.render();
                    if (typeof window.showToast === 'function') {
                        const detail = fetchTimedOut
                            ? ': load timed out after 30s; press Save to retry loading this frame'
                            : (err && err.message ? `: ${err.message}` : '');
                        window.showToast(`❌ Failed to load Frame #${reqFrame}${detail}; edits made before loading finishes cannot be saved and will be discarded on load.`, 4500);
                    }
                    return;
                }
                this.annotations = { objects: [], classifications: [] };
                this.history = [JSON.parse(JSON.stringify(this.annotations))];
                this.historyIndex = 0;
                this.updateSidebarList();
                this.render();
                if (typeof window.showToast === 'function') {
                    const detail = fetchTimedOut
                        ? ': load timed out after 30s; press Save to retry loading this frame'
                        : (err && err.message ? `: ${err.message}` : '');
                    window.showToast(`❌ Failed to load Frame #${reqFrame}${detail}`, 4000);
                }
            })
            .finally(() => { clearFetchTimer(); });
    }

    // Conflict-overwrite gate. Returns true (proceed), false (blocked), or a
    // Promise<boolean> while the confirm dialog is open. The held edit is
    // kept in st.dirtySnapshot (not queued) so cancelling never loses it and
    // never marks the frame Saved; the conflict snapshot is only deleted by
    // a successful save in the pump.
    _conflictGate(frameNum, st, contentJson, opts = {}) {
        const cs = st.conflictSnapshot;
        if (!cs || opts.bypassConflictGate) return true;
        const discarded = (cs.annotationsJson !== contentJson ? 1 : 0)
            + (Array.isArray(cs.previousMines) ? cs.previousMines.length : 0);
        if (discarded === 0) return true;
        if (st._conflictAckFor === cs) return true;
        // Hold the edit so a cancel / frame switch cannot lose it.
        if (!st.dirtySnapshot || st.dirtySnapshot.annotationsJson !== contentJson
            || st.status === 'clean') {
            st.editGen += 1;
            st.dirtySnapshot = {
                frameNumber: frameNum,
                annotationsJson: contentJson,
                editGen: st.editGen,
                expectedVersion: st.version ?? this.currentVersion,
                fromConflictResolution: Boolean(st.dirtySnapshot
                    && st.dirtySnapshot.fromConflictResolution
                    && st.dirtySnapshot.annotationsJson === contentJson)
            };
        }
        if (st._conflictGatePromise && st._conflictGateFor === cs) {
            return st._conflictGatePromise;
        }
        if (st._conflictDeclinedFor === cs && !opts.explicit) {
            this._toastThrottled(`conflict_declined:${frameNum}`,
                `Frame #${frameNum} was not saved: it still has ${discarded} preserved conflict edit(s). Use Restore My Edits / Keep Server, or press Save to confirm discarding them.`, 4500);
            this._syncSaveBadge();
            return false;
        }
        const loadSeq = this._loadSeq;
        // Only the in-app confirm dialog: never fall back to a native
        // browser confirm. If z2yConfirm is unavailable, block the save
        // (edit stays held) and say why.
        const confirmFn = (typeof window !== 'undefined' && typeof window.z2yConfirm === 'function')
            ? window.z2yConfirm
            : null;
        if (!confirmFn) {
            this._toastThrottled(`conflict_unresolved:${frameNum}`,
                `Frame #${frameNum} was not saved: it still has ${discarded} preserved conflict edit(s) and the confirm dialog is unavailable. Use Restore My Edits / Keep Server first.`, 4500);
            this._syncSaveBadge();
            return false;
        }
        const promise = Promise.resolve(confirmFn(
            `Frame #${frameNum} has ${discarded} preserved conflict edit(s). Saving now will discard them. Continue?`
        )).then(ok => {
            if (st._conflictGatePromise === promise) {
                st._conflictGatePromise = null;
                st._conflictGateFor = null;
            }
            // A frame switch or a newer 409 while confirming invalidates it.
            if (this._loadSeq !== loadSeq || this.currentFrame !== frameNum
                || st.conflictSnapshot !== cs) {
                if (typeof window.showToast === 'function') {
                    window.showToast(`Frame #${frameNum} was not saved: the conflict changed while confirming. Your edit is kept; press Save on that frame to retry.`, 4500);
                }
                this._syncSaveBadge();
                return false;
            }
            if (ok) {
                st._conflictAckFor = cs;
                st._conflictDeclinedFor = null;
                return true;
            }
            st._conflictDeclinedFor = cs;
            this._syncSaveBadge();
            if (typeof window.showToast === 'function') {
                window.showToast(`Frame #${frameNum} was not saved; ${discarded} preserved conflict edit(s) kept.`, 4000);
            }
            return false;
        });
        st._conflictGatePromise = promise;
        st._conflictGateFor = cs;
        return promise;
    }

    _startSavePump() {
        if (this._isSaving && this._savePumpPromise) return this._savePumpPromise;
        this._savePumpPromise = this._pumpSaveQueue();
        this._savePromise = this._savePumpPromise;
        return this._savePumpPromise;
    }

    // Canvas reverted to exactly the server content while an older failed /
    // gate-held snapshot is still stashed: drop the stash so Retry/flush
    // cannot resurrect the reverted edit. A preserved conflict snapshot is
    // separate and stays for Restore / Keep Server.
    _clearRevertedDirtySnapshot(frameNum = this.currentFrame) {
        if (frameNum !== this.currentFrame || this._canvasFrame !== frameNum) return false;
        const st = this._getFrameState(frameNum);
        if (!st.dirtySnapshot || st.status === 'saving') return false;
        if (st.lastSavedJson === undefined) return false;
        const contentJson = JSON.stringify(this.annotations);
        if (contentJson !== st.lastSavedJson) return false;
        if (st.dirtySnapshot.annotationsJson === contentJson) return false;
        st.dirtySnapshot = null;
        if (this._pendingSaves) this._pendingSaves.delete(frameNum);
        if (this._saveQueue) this._saveQueue.delete(frameNum);
        if (this._failedSaves) this._failedSaves.delete(frameNum);
        st.status = st.conflictSnapshot ? 'conflict' : 'clean';
        st.lastError = null;
        this._syncSaveBadge();
        return true;
    }

    _enqueueSaveSnapshot(frameNum, st, snapshot, startPump = true) {
        if (!this._saveQueue) this._saveQueue = new Set();
        if (!this._pendingSaves) this._pendingSaves = new Map();
        if (!this._failedSaves) this._failedSaves = new Map();
        // Identical content already queued/saving (e.g. two continuations
        // sharing one conflict-gate promise): enqueueing again would POST
        // the same content twice and white-bump the version.
        if ((st.status === 'queued' || st.status === 'saving') && st.dirtySnapshot
            && st.dirtySnapshot.annotationsJson === snapshot.annotationsJson) {
            return startPump ? this._startSavePump() : null;
        }
        st.dirtySnapshot = snapshot;
        st.status = 'queued';
        st.lastError = null;
        this._failedSaves.delete(frameNum);
        this._pendingSaves.set(frameNum, snapshot);
        this._saveQueue.add(frameNum);
        this._syncSaveBadge();
        return startPump ? this._startSavePump() : null;
    }

    // Bounded wait for flush/retry: a hung save pump must report a timeout
    // failure instead of livelocking the caller forever. The underlying
    // save keeps running; a later flush/retry can still confirm it.
    _awaitSaveWithDeadline(promise, deadline) {
        const remaining = deadline - Date.now();
        if (remaining <= 0) return Promise.resolve({ timedOut: true });
        let timer = null;
        return Promise.race([
            Promise.resolve(promise).then(
                value => ({ timedOut: false, value: value }),
                error => ({ timedOut: false, error: error })),
            new Promise(resolve => {
                timer = setTimeout(() => resolve({ timedOut: true }), remaining);
            })
        ]).finally(() => { if (timer) clearTimeout(timer); });
    }

    _saveWaitTimeoutResult(extra = {}) {
        if (typeof window.showToast === 'function') {
            window.showToast('Waiting for pending saves timed out after 30s; saves are still in flight and were not confirmed. Please retry.', 4000);
        }
        return Object.assign({
            success: false, timeout: true, reason: 'save_timeout'
        }, extra);
    }

    // Retry every failed / gate-held frame, each with its own version, plus
    // the current frame's unsaved edits. Conflict-only frames are reported,
    // never pretended saved.
    async retryFailedSaves(opts = {}) {
        // A save already queued/saving may be older than the canvas (the
        // user kept editing during it): wait for the pump first, then sync
        // the diverged canvas below. Reporting success before that would
        // pretend the newer edit is saved when it was never POSTed.
        const deadline = Date.now() + 30000;
        while (this._savePumpPromise) {
            const pump = this._savePumpPromise;
            const waited = await this._awaitSaveWithDeadline(pump, deadline);
            if (waited.timedOut) {
                return this._saveWaitTimeoutResult({ retried: [], failedFrames: [], conflictFrames: [] });
            }
            if (this._savePumpPromise === pump) break;
        }
        // Re-checked before every return below: the frame may finish
        // loading while the pump / retries run, and a stale not-ready flag
        // must not misreport a now-loaded frame as blocked (or vice versa).
        let currentNotReady = !this.isFrameReady();
        if (currentNotReady) {
            this._toastThrottled(`frame_not_loaded:${this.currentFrame}`,
                `⏳ Frame #${this.currentFrame} is still loading; please wait for it to load before saving.`, 3000);
        }
        this._clearRevertedDirtySnapshot(this.currentFrame);
        const targets = [];
        const conflictFrames = [];
        // Sync the current frame's latest canvas into its snapshot first.
        if (this.isFrameReady()) {
            const st = this._getFrameState(this.currentFrame);
            const contentJson = JSON.stringify(this.annotations);
            const diverged = st.lastSavedJson === undefined || st.lastSavedJson !== contentJson;
            if (diverged && st.status !== 'queued' && st.status !== 'saving') {
                if (!st.dirtySnapshot || st.dirtySnapshot.annotationsJson !== contentJson) {
                    const keepRestore = Boolean(st.dirtySnapshot
                        && st.dirtySnapshot.fromConflictResolution
                        && st.dirtySnapshot.annotationsJson === contentJson);
                    st.editGen += 1;
                    st.dirtySnapshot = {
                        frameNumber: this.currentFrame,
                        annotationsJson: contentJson,
                        editGen: st.editGen,
                        expectedVersion: st.version ?? this.currentVersion,
                        fromConflictResolution: keepRestore
                    };
                    if (st.status === 'clean') st.status = 'failed';
                }
            }
        }
        this._frameStates.forEach((st, frameNum) => {
            const snap = st.dirtySnapshot;
            const retryable = snap && (st.status === 'failed'
                || (st.status === 'conflict' && st.conflictSnapshot));
            if (retryable) {
                if (snap.fromConflictResolution && st.dismissedGen
                    && st.dismissedGen >= snap.editGen) return;
                targets.push(frameNum);
            } else if (st.conflictSnapshot) {
                conflictFrames.push(frameNum);
            }
        });
        if (targets.length === 0) {
            if (conflictFrames.length > 0) {
                this._updateConflictUI();
                if (typeof window.showToast === 'function') {
                    window.showToast(`Frame(s) ${conflictFrames.map(f => '#' + f).join(', ')} have unresolved conflicts; use Restore My Edits or Keep Server in the banner.`, 4500);
                }
                return { success: false, conflict: true, conflictFrames, retried: [] };
            }
            currentNotReady = !this.isFrameReady();
            if (currentNotReady) {
                // Nothing to save and the frame never loaded (e.g. the
                // load timed out): Save doubles as the load retry, so
                // the edit gate is never a dead end on this frame. A
                // load already in flight is awaited, not restarted
                // (restarting would push its 30s timeout out forever).
                const inFlight = this._fetchInFlight;
                const loadPromise = (inFlight && inFlight.frame === this.currentFrame)
                    ? inFlight.promise.then(() => {
                        if (!this.isFrameReady()
                            && !(this._fetchInFlight
                                && this._fetchInFlight.frame === this.currentFrame)) {
                            return this.fetchAnnotations();
                        }
                        return null;
                    })
                    : this.fetchAnnotations();
                const waitedLoad = await this._awaitSaveWithDeadline(
                    loadPromise, deadline);
                if (waitedLoad.timedOut) {
                    return this._saveWaitTimeoutResult({ retried: [], failedFrames: [], conflictFrames: [] });
                }
                if (!this.isFrameReady()) {
                    return { success: false, blocked: true, reason: 'frame_not_loaded', retried: [] };
                }
            }
            const st = this._getFrameState(this.currentFrame);
            return { success: true, deduped: true, version: st.version, retried: [] };
        }
        const enqueued = [];
        const skipped = [];
        for (const frameNum of targets) {
            const st = this._getFrameState(frameNum);
            const snap = st.dirtySnapshot;
            if (!snap) continue;
            const gate = this._conflictGate(frameNum, st, snap.annotationsJson,
                { explicit: true, bypassConflictGate: Boolean(snap.fromConflictResolution) });
            let allowed = gate;
            if (gate && typeof gate.then === 'function') {
                const waitedGate = await this._awaitSaveWithDeadline(gate, deadline);
                if (waitedGate.timedOut) {
                    return this._saveWaitTimeoutResult({
                        retried: enqueued, skipped,
                        failedFrames: enqueued.filter(f => {
                            const fst = this._getFrameState(f);
                            return fst.status === 'failed' || fst.status === 'conflict';
                        }),
                        conflictFrames: conflictFrames
                    });
                }
                allowed = waitedGate.value;
            }
            if (!allowed) { skipped.push(frameNum); continue; }
            const latest = st.dirtySnapshot || snap;
            latest.expectedVersion = st.version ?? latest.expectedVersion;
            // Start the pump on enqueue, not after the loop: if a later
            // frame's conflict gate times out and we return early, frames
            // already enqueued must still be pumped, not left queued.
            this._enqueueSaveSnapshot(frameNum, st, latest, true);
            enqueued.push(frameNum);
        }
        if (enqueued.length > 0) {
            const waitedPump = await this._awaitSaveWithDeadline(this._startSavePump(), deadline);
            if (waitedPump.timedOut) {
                return this._saveWaitTimeoutResult({
                    retried: enqueued, skipped,
                    failedFrames: enqueued.filter(f => {
                        const fst = this._getFrameState(f);
                        return fst.status === 'failed' || fst.status === 'conflict';
                    }),
                    conflictFrames: conflictFrames.concat(
                        enqueued.filter(f => this._getFrameState(f).conflictSnapshot))
                });
            }
        }
        // The canvas may have diverged again while the pump ran (edit during
        // saving): save that diverged content too instead of reporting the
        // older snapshot's success as if the canvas were saved.
        this._clearRevertedDirtySnapshot(this.currentFrame);
        let stillDiverged = false;
        if (this.isFrameReady()) {
            const st = this._getFrameState(this.currentFrame);
            const contentJson = JSON.stringify(this.annotations);
            const diverged = st.lastSavedJson === undefined || st.lastSavedJson !== contentJson;
            const alreadyStashed = st.dirtySnapshot
                && st.dirtySnapshot.annotationsJson === contentJson
                && (st.status === 'failed' || st.status === 'conflict');
            if (diverged && !alreadyStashed && st.status !== 'queued' && st.status !== 'saving') {
                const waitedSave = await this._awaitSaveWithDeadline(
                    this.saveAnnotations(false, { explicit: true }), deadline);
                if (waitedSave.timedOut) {
                    return this._saveWaitTimeoutResult({
                        retried: enqueued, skipped,
                        failedFrames: enqueued.filter(f => {
                            const fst = this._getFrameState(f);
                            return fst.status === 'failed' || fst.status === 'conflict';
                        }),
                        conflictFrames: conflictFrames.concat(
                            enqueued.filter(f => this._getFrameState(f).conflictSnapshot))
                    });
                }
                const res = waitedSave.value;
                if (!enqueued.includes(this.currentFrame)) enqueued.push(this.currentFrame);
                if (res && res.success === false && !res.conflict) {
                    // saveAnnotations already toasted; fall through to the
                    // status checks below for the honest result.
                }
            }
            const after = this._getFrameState(this.currentFrame);
            stillDiverged = Boolean(this.isFrameReady()
                && (after.lastSavedJson === undefined
                    || after.lastSavedJson !== JSON.stringify(this.annotations))
                && after.status !== 'failed' && after.status !== 'conflict');
        }
        const failedFrames = enqueued.filter(f => {
            const st = this._getFrameState(f);
            return st.status === 'failed' || st.status === 'conflict';
        });
        const stillConflict = conflictFrames.concat(
            enqueued.filter(f => this._getFrameState(f).conflictSnapshot));
        this._syncSaveBadge();
        currentNotReady = !this.isFrameReady();
        return {
            success: !currentNotReady && !stillDiverged
                && failedFrames.length === 0 && skipped.length === 0 && stillConflict.length === 0,
            blocked: currentNotReady || undefined,
            reason: currentNotReady ? 'frame_not_loaded'
                : (stillDiverged ? 'canvas_diverged' : undefined),
            retried: enqueued,
            skipped,
            failedFrames,
            conflictFrames: stillConflict
        };
    }

    // Flush the save queue before server-side batch operations
    // (interpolation / simplify / convert). Aborts on failed/conflict.
    async flushSaves() {
        const deadline = Date.now() + 30000;
        if (this._savePumpPromise) {
            const waited = await this._awaitSaveWithDeadline(this._savePumpPromise, deadline);
            if (waited.timedOut) {
                const failed = [], conflict = [];
                this._frameStates.forEach((st, frameNum) => {
                    if (st.status === 'failed' || st.status === 'saving' || st.status === 'queued') failed.push(frameNum);
                    if (st.conflictSnapshot || st.status === 'conflict') conflict.push(frameNum);
                });
                return this._saveWaitTimeoutResult({ failedFrames: failed, conflictFrames: conflict });
            }
        }
        this._clearRevertedDirtySnapshot(this.currentFrame);
        const blockers = () => {
            const failed = [], conflict = [];
            this._frameStates.forEach((st, frameNum) => {
                if (st.status === 'failed') failed.push(frameNum);
                if (st.conflictSnapshot || st.status === 'conflict') conflict.push(frameNum);
            });
            return { failed, conflict };
        };
        let b = blockers();
        if (b.failed.length || b.conflict.length) {
            return { success: false, failedFrames: b.failed, conflictFrames: b.conflict };
        }
        // Save canvas content that diverged from the server, including an
        // edit made while the previous save was in flight; bounded so a
        // continuously edited canvas reports failure instead of looping.
        for (let attempt = 0; attempt < 2; attempt++) {
            if (!this.isFrameReady()) break;
            const st = this._getFrameState(this.currentFrame);
            const contentJson = JSON.stringify(this.annotations);
            if (!(st.status === 'clean' && st.lastSavedJson !== undefined
                && st.lastSavedJson !== contentJson)) break;
            const waitedSave = await this._awaitSaveWithDeadline(
                this.saveAnnotations(false), deadline);
            if (waitedSave.timedOut) {
                b = blockers();
                if (!b.failed.includes(this.currentFrame)) b.failed.push(this.currentFrame);
                return this._saveWaitTimeoutResult({ failedFrames: b.failed, conflictFrames: b.conflict });
            }
            if (this._savePumpPromise) {
                const waitedPump = await this._awaitSaveWithDeadline(this._savePumpPromise, deadline);
                if (waitedPump.timedOut) {
                    b = blockers();
                    if (!b.failed.includes(this.currentFrame)) b.failed.push(this.currentFrame);
                    return this._saveWaitTimeoutResult({ failedFrames: b.failed, conflictFrames: b.conflict });
                }
            }
            this._clearRevertedDirtySnapshot(this.currentFrame);
            b = blockers();
            if (b.failed.length || b.conflict.length) break;
        }
        b = blockers();
        if (this.isFrameReady()) {
            const st = this._getFrameState(this.currentFrame);
            if (st.status === 'clean' && st.lastSavedJson !== undefined
                && st.lastSavedJson !== JSON.stringify(this.annotations)
                && !b.failed.includes(this.currentFrame)) {
                b.failed.push(this.currentFrame);
            }
        }
        return {
            success: b.failed.length === 0 && b.conflict.length === 0,
            failedFrames: b.failed,
            conflictFrames: b.conflict
        };
    }

    async saveAnnotations(recordHistory = true, opts = {}) {
        const frameNum = this.currentFrame;
        if (!this._saveQueue) this._saveQueue = new Set();
        if (!this._pendingSaves) this._pendingSaves = new Map();
        if (!this._failedSaves) this._failedSaves = new Map();
        if (!this._conflictSaves) this._conflictSaves = new Map();
        const st = this._getFrameState(frameNum);
        const contentJson = JSON.stringify(this.annotations);
        const canvasMismatch = (this._canvasFrame !== undefined && this._canvasFrame !== null && this._canvasFrame !== frameNum);
        if (!st.loaded || st.version == null || canvasMismatch) {
            // Never stash a whole-frame edit made against the not-yet-loaded
            // baseline: replaying it after load would wipe server objects.
            // Edit entries are gated while loading; this is the safety net.
            this._toastThrottled(`frame_not_loaded:${frameNum}`,
                `⏳ Frame #${frameNum} is still loading; please wait for it to load before editing or saving.`, 3000);
            return { success: false, blocked: true, reason: 'frame_not_loaded' };
        }
        this._clearRevertedDirtySnapshot(frameNum);
        // Dedup: identical content already queued/saving, or already saved and
        // unchanged since, must not POST again and white-bump the version.
        if (st.dirtySnapshot && (st.status === 'queued' || st.status === 'saving') &&
            st.dirtySnapshot.annotationsJson === contentJson) {
            return (this._isSaving && this._savePumpPromise)
                ? this._savePumpPromise
                : Promise.resolve({ success: true, deduped: true, version: st.version });
        }
        if (!st.dirtySnapshot && st.status === 'conflict' &&
            st.lastSavedJson !== undefined && st.lastSavedJson === contentJson) {
            // Canvas already matches the server, but the preserved conflict
            // edit is still unresolved: reporting deduped success would lie.
            this._toastThrottled(`conflict_unresolved:${frameNum}`,
                `⚠️ Frame #${frameNum} still has an unresolved conflict; Restore My Edits or Keep Server first.`, 4500);
            return Promise.resolve({ success: false, deduped: true, conflict: true, reason: 'conflict_unresolved', version: st.version });
        }
        if (!st.dirtySnapshot && st.status === 'clean' &&
            st.lastSavedJson !== undefined && st.lastSavedJson === contentJson) {
            return Promise.resolve({ success: true, deduped: true, version: st.version });
        }
        if (recordHistory) {
            this.saveStateToHistory();
        }
        this.updateSidebarList();
        const gate = this._conflictGate(frameNum, st, contentJson, opts);
        const gateWasAsync = Boolean(gate && typeof gate.then === 'function');
        const heldAtGate = st.dirtySnapshot;
        const allowed = gateWasAsync ? await gate : gate;
        if (!allowed) {
            return { success: false, blocked: true, conflict: true, reason: 'conflict_gate' };
        }
        if (gateWasAsync && (st.status === 'queued' || st.status === 'saving')
            && st.dirtySnapshot
            && (st.dirtySnapshot === heldAtGate
                || st.dirtySnapshot.annotationsJson === contentJson
                || (heldAtGate && st.dirtySnapshot.editGen > heldAtGate.editGen))) {
            // Another continuation of the shared gate promise already
            // enqueued this (or a newer) snapshot: do not POST it twice.
            return (this._isSaving && this._savePumpPromise)
                ? this._savePumpPromise
                : Promise.resolve({ success: true, deduped: true, version: st.version });
        }
        // A newer edit may have replaced the held snapshot while confirming;
        // only then is the held snapshot newer than this call's content.
        const held = (gateWasAsync && st.dirtySnapshot && st.status === 'conflict')
            ? st.dirtySnapshot : null;
        let snapshot;
        if (held && held.annotationsJson !== st.lastSavedJson) {
            snapshot = held;
            snapshot.expectedVersion = st.version ?? snapshot.expectedVersion;
        } else {
            st.editGen += 1;
            snapshot = {
                frameNumber: frameNum,
                annotationsJson: contentJson,
                editGen: st.editGen,
                expectedVersion: st.version ?? this.currentVersion
            };
        }
        return this._enqueueSaveSnapshot(frameNum, st, snapshot, true);
    }

    async _pumpSaveQueue() {
        this._isSaving = true;
        let lastResult = null;
        try {
            while (this._saveQueue.size > 0) {
                const saveFrame = this._saveQueue.values().next().value;
                this._saveQueue.delete(saveFrame);
                const st = this._getFrameState(saveFrame);
                const snapshot = st.dirtySnapshot;
                if (!snapshot) {
                    continue;
                }
                st.status = 'saving';
                this._syncSaveBadge();
                const expectedVersion = st.version ?? (this._frameVersions ? this._frameVersions.get(saveFrame) : undefined) ?? snapshot.expectedVersion;
                const payload = {
                    video_uuid: this.videoUuid,
                    frame_number: snapshot.frameNumber,
                    annotations_json: snapshot.annotationsJson,
                    expected_version: expectedVersion
                };
                this._inFlightSaveFrame = saveFrame;
                this._inFlightSaveSnapshot = snapshot;
                if (!this._saveAbortControllers) this._saveAbortControllers = new Map();
                const controller = (typeof AbortController !== 'undefined') ? new AbortController() : null;
                if (controller) this._saveAbortControllers.set(saveFrame, controller);
                // A hung save must not occupy the pump (and every queued
                // frame behind it) forever: abort after 30s, land in
                // failed, and let Retry resend the retained snapshot.
                // saveTimedOut distinguishes this from a dismiss abort.
                let saveTimedOut = false;
                let saveTimeoutId = null;
                if (controller) {
                    saveTimeoutId = setTimeout(() => {
                        saveTimedOut = true;
                        try { controller.abort(); } catch (_e) {}
                    }, 30000);
                }
                try {
                    const fetchOpts = {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    };
                    if (controller) fetchOpts.signal = controller.signal;
                    const res = await fetch('/saveFrameAnnotations', fetchOpts);
                    if (snapshot.fromConflictResolution && !saveTimedOut && ((st.dismissedGen && st.dismissedGen >= snapshot.editGen) || (controller && controller.signal && controller.signal.aborted))) {
                        lastResult = { success: false, aborted: true, reason: 'dismissed' };
                        continue;
                    }
                    let data = null;
                    let parseErr = null;
                    try { data = await res.json(); } catch(e) { parseErr = e; }
                    const validObj = Boolean(data && typeof data === 'object' && !Array.isArray(data));
                    if (res.status === 409 || (validObj && data.conflict)) {
                        const modBy = (validObj && data.last_modified_by) ? data.last_modified_by : 'another user';
                        const curVer = (validObj && Number.isInteger(data.current_version)) ? data.current_version : undefined;
                        const msg = `⚠️ Concurrency Conflict: Frame #${saveFrame} was updated by ${modBy} (v${curVer ?? '?'}). Reloading latest annotations...`;
                        if (curVer) {
                            st.version = curVer;
                            if (this._frameVersions) this._frameVersions.set(saveFrame, curVer);
                            if (saveFrame === this.currentFrame) {
                                this.currentVersion = curVer;
                            }
                        }
                        let droppedOldestNote = '';
                        if (st.dirtySnapshot) {
                            const prevMines = (st.conflictSnapshot && Array.isArray(st.conflictSnapshot.previousMines))
                                ? st.conflictSnapshot.previousMines.slice()
                                : [];
                            let droppedPreviousMines = (st.conflictSnapshot && st.conflictSnapshot.droppedPreviousMines) || 0;
                            if (st.conflictSnapshot && st.conflictSnapshot.annotationsJson && st.conflictSnapshot.annotationsJson !== st.dirtySnapshot.annotationsJson) {
                                prevMines.push({
                                    annotationsJson: st.conflictSnapshot.annotationsJson,
                                    editGen: st.conflictSnapshot.editGen,
                                    serverVersion: st.conflictSnapshot.serverVersion,
                                    lastModifiedBy: st.conflictSnapshot.lastModifiedBy
                                });
                                while (prevMines.length > 10) {
                                    prevMines.shift();
                                    droppedPreviousMines += 1;
                                    droppedOldestNote = ` Oldest preserved conflict edit dropped (history capped at 10, ${droppedPreviousMines} dropped so far).`;
                                }
                            }
                            st._conflictAckFor = null;
                            st._conflictDeclinedFor = null;
                            st.conflictSnapshot = {
                                frameNumber: saveFrame,
                                annotationsJson: st.dirtySnapshot.annotationsJson,
                                editGen: st.dirtySnapshot.editGen,
                                serverVersion: curVer || st.version,
                                lastModifiedBy: modBy,
                                previousMines: prevMines,
                                droppedPreviousMines
                            };
                            this._conflictSaves.set(saveFrame, st.conflictSnapshot);
                        }
                        st.dirtySnapshot = null;
                        st.status = 'conflict';
                        this._syncSaveBadge();
                        st.loaded = false;
                        if (saveFrame === this.currentFrame) {
                            // Reloading the server version under a live drag:
                            // cancel it (and the selection it points at) so
                            // the gated mouseup cannot leave a button-less
                            // drag to revive on the reloaded canvas.
                            this._cancelAnnotatorInteraction(true);
                        }
                        // Canvas still shows the conflicted mine during reload;
                        // only edits diverging from it count as blocked edits.
                        st._notLoadedBaselineJson = snapshot.annotationsJson;
                        if (saveFrame === this.currentFrame) {
                            this._canvasFrame = null;
                        }
                        this._pendingSaves.delete(saveFrame);
                        this._failedSaves.delete(saveFrame);
                        this._updateConflictUI();
                        if (typeof window.showToast === 'function') {
                            window.showToast(msg + droppedOldestNote, 5000);
                        } else {
                            window.sysAlert(msg + droppedOldestNote, "error");
                        }
                        if (saveFrame === this.currentFrame) {
                            this.fetchAnnotations();
                        }
                        lastResult = validObj ? data : { success: false, conflict: true, status: 409 };
                        continue;
                    }
                    const versionAdvanced = expectedVersion == null || (validObj && data.version === expectedVersion + 1);
                    if (!res.ok || parseErr || !validObj || data.success !== true || !Number.isInteger(data.version) || data.version < 1 || !versionAdvanced) {
                        const detail = (validObj && data.message) ? data.message : (parseErr ? 'Invalid JSON response from server' : (!versionAdvanced ? 'Server did not advance version' : 'Server error'));
                        const errMsg = `❌ Annotation save failed (HTTP ${res.status}): ${detail}`;
                        st.status = 'failed';
                        this._syncSaveBadge();
                        st.lastError = errMsg;
                        this._failedSaves.set(saveFrame, st.dirtySnapshot || snapshot);
                        this._pendingSaves.delete(saveFrame);
                        if (typeof window.showToast === 'function') {
                            window.showToast(errMsg, 5000);
                        } else {
                            window.sysAlert(errMsg, "error");
                        }
                        lastResult = { success: false, status: res.status, ...(validObj ? data : {}) };
                        continue;
                    }
                    if (Array.isArray(data.warnings) && data.warnings.length) {
                        if (typeof window.sysWarnings === 'function') {
                            window.sysWarnings('Save warnings', data.warnings);
                        } else if (typeof window.showToast === 'function') {
                            window.showToast(`⚠️ ${data.warnings.join(' ')}`, 6000);
                        }
                    }
                    if (data.version) {
                        st.version = data.version;
                        if (this._frameVersions) this._frameVersions.set(saveFrame, data.version);
                        if (saveFrame === this.currentFrame) {
                            this.currentVersion = data.version;
                        }
                    }
                    st.savedGen = Math.max(st.savedGen, snapshot.editGen);
                    st.lastSavedJson = snapshot.annotationsJson;
                    if (saveFrame === this.currentFrame) {
                        this._loadedAnnotationsJson = snapshot.annotationsJson;
                    }
                    if (st.dirtySnapshot && st.dirtySnapshot.editGen > snapshot.editGen) {
                        // A newer edit arrived while this save was in flight; re-queue with bumped version
                        if (snapshot.discardedConflictCount) {
                            st.dirtySnapshot.discardedConflictCount = snapshot.discardedConflictCount;
                        }
                        st.status = 'queued';
                        this._syncSaveBadge();
                        this._pendingSaves.set(saveFrame, st.dirtySnapshot);
                        this._saveQueue.add(saveFrame);
                    } else {
                        st.dirtySnapshot = null;
                        st.status = 'clean';
                        this._syncSaveBadge();
                        st.lastError = null;
                        this._pendingSaves.delete(saveFrame);
                        this._failedSaves.delete(saveFrame);
                        // A newer successful save on this same frame supersedes its older conflict snapshot.
                        // That discard (e.g. an edit replayed from the 409 reload
                        // window) must never be silent: count the mine (unless
                        // this save IS the mine) plus any older preserved edits.
                        const supersededCs = st.conflictSnapshot;
                        st.conflictSnapshot = null;
                        st._conflictAckFor = null;
                        st._conflictDeclinedFor = null;
                        this._conflictSaves.delete(saveFrame);
                        this._updateConflictUI();
                        if (supersededCs && !snapshot.fromConflictResolution && typeof window.showToast === 'function') {
                            const discarded = (supersededCs.annotationsJson !== snapshot.annotationsJson ? 1 : 0)
                                + (Array.isArray(supersededCs.previousMines) ? supersededCs.previousMines.length : 0);
                            if (discarded > 0) {
                                window.showToast(`⚠️ Saved Frame #${saveFrame}; ${discarded} preserved conflict edit(s) were discarded.`, 5000);
                            }
                        }
                        if (snapshot.discardedConflictCount > 0 && typeof window.showToast === 'function') {
                            window.showToast(`⚠️ Restored preserved edit on Frame #${saveFrame}; ${snapshot.discardedConflictCount} other preserved conflict edit(s) were discarded.`, 5000);
                        }
                    }
                    lastResult = data;
                } catch (err) {
                    if (snapshot.fromConflictResolution && !saveTimedOut && ((st.dismissedGen && st.dismissedGen >= snapshot.editGen) || (controller && controller.signal && controller.signal.aborted))) {
                        lastResult = { success: false, aborted: true, reason: 'dismissed' };
                        continue;
                    }
                    console.error('[AnnotationCore] Failed to save annotations:', err);
                    st.status = 'failed';
                        this._syncSaveBadge();
                    st.lastError = saveTimedOut ? 'Save timed out after 30s' : String(err);
                    this._failedSaves.set(saveFrame, st.dirtySnapshot || snapshot);
                    this._pendingSaves.delete(saveFrame);
                    if (typeof window.showToast === 'function') {
                        window.showToast(saveTimedOut
                            ? '❌ Annotation save timed out after 30s; your edit is kept, please retry.'
                            : '❌ Annotation save failed! Check network or reload page.', 5000);
                    } else {
                        window.sysAlert(saveTimedOut
                            ? 'Annotation save timed out after 30s; your edit is kept, please retry.'
                            : 'Annotation save failed, check network connection!', 'error');
                    }
                    lastResult = { success: false, error: err, timeout: saveTimedOut || undefined };
                } finally {
                    if (saveTimeoutId) clearTimeout(saveTimeoutId);
                    if (this._saveAbortControllers) this._saveAbortControllers.delete(saveFrame);
                    this._inFlightSaveFrame = null;
                    this._inFlightSaveSnapshot = null;
                }
            }
            return lastResult;
        } finally {
            this._isSaving = false;
            this._syncSaveBadge();
            this._savePumpPromise = null;
        }
    }

    _flushSave() {
        return this._pumpSaveQueue();
    }

    updateSidebarList() {
        if (this.annotator && typeof this.annotator.updateSidebarList === 'function'
            && !document.getElementById('segmentation-object-list')) {
            this.annotator.updateSidebarList();
        }
        const countSpan = document.getElementById('segmentation-count');
        const listDiv = document.getElementById('segmentation-object-list');
        if (!listDiv) {
            if (typeof window.renderAttributePanel === 'function') {
                window.renderAttributePanel(this.getSelectedObject());
            }
            if (this.annotator && typeof this.annotator.syncFrameAttributesPanel === 'function') {
                this.annotator.syncFrameAttributesPanel();
            }
            return;
        }

        const objects = this.getSortedObjects();
        if (countSpan) countSpan.textContent = objects.length;

        listDiv.innerHTML = '';
        if (!objects.length) {
            const empty = document.createElement('div');
            empty.className = 'text-muted small p-2';
            empty.textContent = 'No objects on this frame';
            listDiv.appendChild(empty);
        }
        objects.forEach((obj, idx) => {
            const isSelected = obj.id === this.selectedObjectId;
            const item = document.createElement('div');
            item.className = `d-flex justify-content-between align-items-center p-2 mb-1 border rounded ${isSelected ? 'bg-surface-secondary text-main' : 'bg-surface text-main'}`;
            item.style.borderColor = isSelected ? 'var(--color-primary-accent)' : 'var(--border-color)';
            item.style.cursor = 'pointer';

            const name = document.createElement('span');
            name.className = 'font-weight-bold small text-truncate';
            const typeLabel = (obj.type || 'bbox').toUpperCase();
            const countInfo = obj.type === 'points' ? ` (${(obj.points || []).length} pts)` : '';
            const occInfo = obj.occluded ? ' [OCC]' : '';
            name.textContent = `#${idx + 1} [${typeLabel}] ${obj.label || 'object'}${countInfo}${occInfo}`;
            item.appendChild(name);

            const controls = document.createElement('span');
            controls.className = 'd-flex align-items-center';
            const mkBtn = (text, title, fn) => {
                const b = document.createElement('button');
                b.className = 'btn btn-sm btn-link p-0 px-1 text-muted';
                b.innerHTML = text;
                b.title = title;
                b.onclick = (e) => { e.stopPropagation(); fn(); };
                return b;
            };
            controls.appendChild(mkBtn('<i class="bi bi-arrow-up"></i>', 'Bring forward (z-order)', () => {
                this.selectedObjectId = obj.id; this.reorderSelected('forward');
            }));
            controls.appendChild(mkBtn('<i class="bi bi-arrow-down"></i>', 'Send backward (z-order)', () => {
                this.selectedObjectId = obj.id; this.reorderSelected('backward');
            }));
            this.appendObjectActionButtons(controls, obj);
            const delBtn = document.createElement('button');
            delBtn.className = 'btn btn-sm btn-danger py-0 px-2 ml-1';
            delBtn.innerHTML = '<i class="bi bi-trash"></i>';
            delBtn.onclick = (e) => {
                e.stopPropagation();
                if (!this.guardFrameReady('delete objects')) return;
                const current = this.getSortedObjects();
                const realIdx = this.annotations.objects.findIndex(o => o.id === obj.id);
                if (realIdx >= 0) this.annotations.objects.splice(realIdx, 1);
                if (this.selectedObjectId === obj.id) this.selectedObjectId = null;
                this.saveAnnotations();
                this.updateSidebarList();
                this.render();
            };
            controls.appendChild(delBtn);
            item.appendChild(controls);

            item.onclick = () => {
                this.selectedObjectId = obj.id;
                this.updateSidebarList();
                this.render();
            };

            listDiv.appendChild(item);
        });
        if (this.annotator && typeof this.annotator.syncControlsWithSelected === 'function') {
            this.annotator.syncControlsWithSelected();
        }
        if (typeof window.renderAttributePanel === 'function') {
            window.renderAttributePanel(this.getSelectedObject());
        }
    }

    _isObbPreviewMode() {
        return this.annotationType === 'obb' || (
            this.annotationType === 'mixed'
            && this.annotator
            && this.annotator.tool === 'obb'
        );
    }

    _isPointsPreviewMode() {
        return this.annotationType === 'points' || (
            this.annotationType === 'mixed'
            && this.annotator
            && this.annotator.tool === 'points'
        );
    }

    _drawPreviewCentroidDot(ctx, polyPoints, box) {
        let cx = null, cy = null;
        if (polyPoints && polyPoints.length >= 3) {
            let area = 0, ax = 0, ay = 0;
            for (let i = 0; i < polyPoints.length; i++) {
                const p0 = polyPoints[i], p1 = polyPoints[(i + 1) % polyPoints.length];
                const cross = p0[0] * p1[1] - p1[0] * p0[1];
                area += cross;
                ax += (p0[0] + p1[0]) * cross;
                ay += (p0[1] + p1[1]) * cross;
            }
            if (Math.abs(area) > 1e-3) {
                cx = ax / (3 * area);
                cy = ay / (3 * area);
            }
        }
        if ((cx === null || cy === null) && box && box.length >= 4) {
            cx = (box[0] + box[2]) / 2;
            cy = (box[1] + box[3]) / 2;
        }
        if (cx === null || cy === null) return;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, this.screenToCanvasPx(4.5), 0, Math.PI * 2);
        ctx.fillStyle = '#22C55E';
        ctx.fill();
        ctx.strokeStyle = '#09090B';
        ctx.lineWidth = this.screenToCanvasPx(1.5);
        ctx.stroke();
        ctx.restore();
    }

    render() {
        this._syncSaveBadge();
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.save();

        if (this.annotator && this.annotator.render) {
            this.annotator.render(this.ctx, this.annotations, this.selectedObjectId);
            this.ctx.setLineDash([]);
            this.ctx.shadowBlur = 0;
            this.ctx.globalAlpha = 1.0;
        }

        if (typeof window.suggestionBboxes !== 'undefined' && window.suggestionBboxes.length > 0) {
            const thresholdInput = document.getElementById('suggestion-threshold');
            const threshold = thresholdInput ? parseFloat(thresholdInput.value) : 0.5;
            const useObbSug = this._isObbPreviewMode();
            window.suggestionBboxes.forEach((sug, sugIndex) => {
                if (sug.score >= threshold) {
                    let polyPoints = (useObbSug && sug.obb && Array.isArray(sug.obb.corners) && sug.obb.corners.length >= 4)
                        ? sug.obb.corners
                        : sug.polygon;
                    if (!polyPoints || polyPoints.length < 3) {
                        const b = sug.box;
                        polyPoints = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
                    }
                    this.ctx.beginPath();
                    this.ctx.moveTo(polyPoints[0][0], polyPoints[0][1]);
                    for (let i = 1; i < polyPoints.length; i++) {
                        this.ctx.lineTo(polyPoints[i][0], polyPoints[i][1]);
                    }
                    this.ctx.closePath();
                    if (!useObbSug && sug.holes && sug.holes.length > 0) {
                        for (let hole of sug.holes) {
                            if (hole && hole.length >= 3) {
                                this.ctx.moveTo(hole[0][0], hole[0][1]);
                                for (let i = 1; i < hole.length; i++) {
                                    this.ctx.lineTo(hole[i][0], hole[i][1]);
                                }
                                this.ctx.closePath();
                            }
                        }
                    }
                    if (typeof window.hoveredSuggestionIndex !== 'undefined'
                        && window.hoveredSuggestionIndex === sugIndex) {
                        this.ctx.strokeStyle = '#FACC15';
                        this.ctx.lineWidth = this.screenToCanvasPx(2.5);
                        this.ctx.fillStyle = 'rgba(250, 204, 21, 0.28)';
                    } else {
                        this.ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
                        this.ctx.lineWidth = this.screenToCanvasPx(1.5);
                        this.ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
                    }
                    this.ctx.fill('evenodd');
                    this.ctx.stroke();
                    if (this._isPointsPreviewMode()) {
                        this._drawPreviewCentroidDot(this.ctx, polyPoints, sug.box);
                    }
                }
            });
        }

        // Preview / LAM temp geometry carries the frame it was predicted
        // on; never draw it on a different frame (unlabeled = not drawn).
        if (typeof window.interactivePreviewBboxes !== 'undefined' && window.interactivePreviewBboxes.length > 0
            && window.interactivePreviewFrame === this.currentFrame) {
            const thresholdInput = document.getElementById('result-threshold');
            const threshold = thresholdInput ? parseFloat(thresholdInput.value) : 0.5;
            window.interactivePreviewBboxes.forEach((res, index) => {
                if (res.score >= threshold) {
                    const useObbPreview = this._isObbPreviewMode() && res.obb && Array.isArray(res.obb.corners) && res.obb.corners.length >= 4;
                    let polyPoints = useObbPreview ? res.obb.corners : res.polygon;
                    if (!polyPoints || polyPoints.length < 3) {
                        const b = res.box;
                        polyPoints = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
                    }
                    this.ctx.beginPath();
                    this.ctx.moveTo(polyPoints[0][0], polyPoints[0][1]);
                    for (let i = 1; i < polyPoints.length; i++) {
                        this.ctx.lineTo(polyPoints[i][0], polyPoints[i][1]);
                    }
                    this.ctx.closePath();
                    if (!useObbPreview && res.holes && res.holes.length > 0) {
                        for (let hole of res.holes) {
                            if (hole && hole.length >= 3) {
                                this.ctx.moveTo(hole[0][0], hole[0][1]);
                                for (let i = 1; i < hole.length; i++) {
                                    this.ctx.lineTo(hole[i][0], hole[i][1]);
                                }
                                this.ctx.closePath();
                            }
                        }
                    }

                    if (typeof window.hoveredPreviewIndex !== 'undefined' && window.hoveredPreviewIndex === index) {
                        this.ctx.strokeStyle = '#FACC15';
                        this.ctx.lineWidth = this.screenToCanvasPx(3.0);
                        this.ctx.fillStyle = 'rgba(250, 204, 21, 0.35)';
                    } else {
                        this.ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
                        this.ctx.lineWidth = this.screenToCanvasPx(2.0);
                        this.ctx.fillStyle = 'rgba(245, 158, 11, 0.15)';
                    }

                    this.ctx.fill('evenodd');
                    this.ctx.stroke();
                    if (this._isPointsPreviewMode()) {
                        this._drawPreviewCentroidDot(this.ctx, polyPoints, res.box);
                    }

                    if (useObbPreview && typeof window.hoveredPreviewIndex !== 'undefined' && window.hoveredPreviewIndex === index && res.obb.orientation_axis && res.obb.orientation_axis.length >= 2) {
                        const axis = res.obb.orientation_axis;
                        this.ctx.save();
                        this.ctx.beginPath();
                        this.ctx.moveTo(axis[0][0], axis[0][1]);
                        this.ctx.lineTo(axis[1][0], axis[1][1]);
                        this.ctx.strokeStyle = '#FACC15';
                        this.ctx.lineWidth = this.screenToCanvasPx(1.5);
                        this.ctx.setLineDash([this.screenToCanvasPx(4), this.screenToCanvasPx(3)]);
                        this.ctx.stroke();
                        this.ctx.restore();
                    }
                }
            });
        }

        if (window.isInteractiveMode) {
            const d5 = this.screenToCanvasPx(5);
            const d3 = this.screenToCanvasPx(3);
            if (typeof window.positiveExampleBboxes !== 'undefined' && window.positiveExampleBboxes.length > 0) {
                this.ctx.strokeStyle = '#22C55E';
                this.ctx.lineWidth = this.screenToCanvasPx(2.0);
                this.ctx.setLineDash([d5, d3]);
                window.positiveExampleBboxes.forEach(box => {
                    if (box) {
                        const x1 = box.x1 !== undefined ? box.x1 : box[0];
                        const y1 = box.y1 !== undefined ? box.y1 : box[1];
                        const x2 = box.x2 !== undefined ? box.x2 : box[2];
                        const y2 = box.y2 !== undefined ? box.y2 : box[3];
                        this.ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    }
                });
                this.ctx.setLineDash([]);
            }
            if (typeof window.negativeExampleBboxes !== 'undefined' && window.negativeExampleBboxes.length > 0) {
                this.ctx.strokeStyle = '#EF4444';
                this.ctx.lineWidth = this.screenToCanvasPx(2.0);
                this.ctx.setLineDash([d5, d3]);
                window.negativeExampleBboxes.forEach(box => {
                    if (box) {
                        const x1 = box.x1 !== undefined ? box.x1 : box[0];
                        const y1 = box.y1 !== undefined ? box.y1 : box[1];
                        const x2 = box.x2 !== undefined ? box.x2 : box[2];
                        const y2 = box.y2 !== undefined ? box.y2 : box[3];
                        this.ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    }
                });
                this.ctx.setLineDash([]);
            }
        }

        if (typeof window.tempLamPolygon !== 'undefined' && window.tempLamPolygon
            && window.tempLamFrame === this.currentFrame) {
            const polyPoints = window.tempLamPolygon;
            this.ctx.beginPath();
            this.ctx.moveTo(polyPoints[0][0], polyPoints[0][1]);
            for (let i = 1; i < polyPoints.length; i++) {
                this.ctx.lineTo(polyPoints[i][0], polyPoints[i][1]);
            }
            this.ctx.closePath();
            if (typeof window.tempLamHoles !== 'undefined' && window.tempLamHoles && window.tempLamHoles.length > 0) {
                for (let hole of window.tempLamHoles) {
                    if (hole && hole.length >= 3) {
                        this.ctx.moveTo(hole[0][0], hole[0][1]);
                        for (let i = 1; i < hole.length; i++) {
                            this.ctx.lineTo(hole[i][0], hole[i][1]);
                        }
                        this.ctx.closePath();
                    }
                }
            }
            this.ctx.strokeStyle = '#F59E0B';
            this.ctx.lineWidth = this.screenToCanvasPx(2.5);
            this.ctx.fillStyle = 'rgba(245, 158, 11, 0.24)';
            this.ctx.fill('evenodd');
            this.ctx.stroke();
        }

        if (window.isSamModeActive && this.selectedObjectId && this.annotations && Array.isArray(this.annotations.objects)) {
            const selObj = this.annotations.objects.find(o => o.id === this.selectedObjectId);
            if (selObj && Array.isArray(selObj._samPrompts) && selObj._samPrompts.length > 0) {
                const pr = this.screenToCanvasPx(5.5);
                const lw = this.screenToCanvasPx(1.5);
                selObj._samPrompts.forEach(p => {
                    this.ctx.save();
                    this.ctx.beginPath();
                    this.ctx.arc(p.x, p.y, pr + this.screenToCanvasPx(1), 0, Math.PI * 2);
                    this.ctx.strokeStyle = '#09090B';
                    this.ctx.lineWidth = this.screenToCanvasPx(1);
                    this.ctx.stroke();
                    this.ctx.beginPath();
                    this.ctx.arc(p.x, p.y, pr, 0, Math.PI * 2);
                    this.ctx.fillStyle = p.label === 0 ? '#EF4444' : '#22C55E';
                    this.ctx.strokeStyle = '#ffffff';
                    this.ctx.lineWidth = lw;
                    this.ctx.fill();
                    this.ctx.stroke();
                    this.ctx.restore();
                });
            }
        }

        if (this.crosshairEnabled() && this.currentMousePos) {
            this.ctx.save();
            const cd4 = this.screenToCanvasPx(4);
            this.ctx.setLineDash([cd4, cd4]);
            [['rgba(0, 0, 0, 0.45)', 2.0], ['rgba(255, 255, 255, 0.75)', 1.0]].forEach(([style, w]) => {
                this.ctx.strokeStyle = style;
                this.ctx.lineWidth = this.screenToCanvasPx(w);
                this.ctx.beginPath();
                this.ctx.moveTo(this.currentMousePos.x, 0);
                this.ctx.lineTo(this.currentMousePos.x, this.canvas.height);
                this.ctx.moveTo(0, this.currentMousePos.y);
                this.ctx.lineTo(this.canvas.width, this.currentMousePos.y);
                this.ctx.stroke();
            });
            this.ctx.restore();
        }

        this.ctx.restore();
    }
}