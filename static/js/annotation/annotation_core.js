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
        if (this._canvasFrame !== undefined && this._canvasFrame !== null && this._canvasFrame !== this.currentFrame) {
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
        if (this._canvasFrame !== undefined && this._canvasFrame !== null && this._canvasFrame !== this.currentFrame) {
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
            if (e.code === 'Space' && !this.isSpacePressed) {
                e.preventDefault();
                this.isSpacePressed = true;
                this.canvas.style.cursor = 'grab';
            }
        });

        window.addEventListener('keyup', (e) => {
            if (e.code === 'Space') {
                this.isSpacePressed = false;
                this.canvas.style.cursor = 'default';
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
            this.currentMousePos = pt;
            if (this.showCrosshair || window.isCrosshairEnabled) {
                this.render();
            }

            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;

            if (this.annotator && this.annotator.onMouseMove) {
                this.annotator.onMouseMove(pt, e);
            }
        });

        window.addEventListener('mouseup', (e) => {
            if (this.isPanning) {
                this.isPanning = false;
                this.canvas.style.cursor = this.isSpacePressed ? 'grab' : 'default';
                return;
            }

            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;

            if (this.annotator && this.annotator.onMouseUp) {
                const pt = this.getCanvasPoint(e);
                this.annotator.onMouseUp(pt, e);
            }
        });

        container.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            if (window.isInteractiveMode || window.isSamModeActive || window.isLamModeActive) return;
            if (this.annotator && this.annotator.onContextMenu) {
                const pt = this.getCanvasPoint(e);
                this.annotator.onContextMenu(pt, e);
            }
        });

        container.addEventListener('mouseleave', () => {
            this.currentMousePos = null;
            if (this.showCrosshair || window.isCrosshairEnabled) {
                this.render();
            }
        });
    }


    screenToCanvasPx(screenPx) {
        const clientW = (this.image && this.image.clientWidth) ? this.image.clientWidth : ((this.canvas && this.canvas.getBoundingClientRect().width) / (this.zoom || 1)) || 1;
        const naturalW = (this.image && this.image.naturalWidth) ? this.image.naturalWidth : (this.canvas ? this.canvas.width : 1) || 1;
        const screenRatio = (clientW * (this.zoom || 1.0)) / naturalW;
        return Math.max(0.5, screenPx / Math.max(0.001, screenRatio));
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
        const memDirty = Boolean(cur.loaded && this._loadedAnnotationsJson &&
            this._canvasFrame === this.currentFrame &&
            !this._annotationsEqualToJson(this._loadedAnnotationsJson));
        if (memDirty) { anyDirty = true; if (worst === 'clean') worst = 'dirty'; }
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
            conflict: ['badge-danger', 'Conflict' + (ver ? ' v' + ver : '')]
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
        this.currentFrame = frameNumber;
        // Cancel in-progress annotator state so strokes/drags don't land on the new frame.
        if (this.annotator) {
            const a = this.annotator;
            try { if (typeof a.cancelCurrent === 'function') a.cancelCurrent(); } catch (_e) {}
            ['currentPolygonPoints','currentHolePoints','polygonPoints','pointsBuffer'].forEach(k => { if (Array.isArray(a[k])) a[k] = []; });
            ['isDrawing','isDrawingNew','isInteracting','isDragging','isPainting','isPlacingNewInstance','isFreeformAdding'].forEach(k => { if (k in a) a[k] = false; });
            ['dragState','startPoint','activeNewInstance','brushStroke'].forEach(k => { if (k in a) a[k] = null; });
        }
        this._syncSaveBadge();
        this.selectedObjectId = null;
        this.history = [];
        this.historyIndex = -1;
        const st = this._getFrameState(frameNumber);
        if ((st.status === 'saving' || st.status === 'queued' || st.status === 'failed') && st.dirtySnapshot) {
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
        const hasUnsavedInMemoryEdit = Boolean(
            !hadInFlightRestore && !st.dirtySnapshot &&
            frameNum === this.currentFrame && st.loaded && this._loadedAnnotationsJson &&
            !this._annotationsEqualToJson(this._loadedAnnotationsJson)
        );
        if (hasUnsavedInMemoryEdit) {
            st.conflictSnapshot = null;
            if (this._conflictSaves) this._conflictSaves.delete(frameNum);
            this._updateConflictUI();
            if (typeof window.showToast === 'function') {
                window.showToast(`⚠️ Cleared conflict banner while preserving unsaved local edits on Frame #${frameNum}.`, 3500);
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
        const startGen = st.editGen;
        const startAnnotationsJson = JSON.stringify(this.annotations);
        if (!st.loaded && st._notLoadedBaselineJson === undefined) {
            st._notLoadedBaselineJson = startAnnotationsJson;
        }
        const isDismissRefetch = Boolean(st.dismissedGen && st.dismissedGen === startGen && st.status === 'clean' && !st.conflictSnapshot);
        // Wait for any in-flight or queued save targeting reqFrame so we never fetch stale server state
        while ((st.status === 'queued' || st.status === 'saving') && (this._savePumpPromise || this._savePromise)) {
            try {
                await (this._savePumpPromise || this._savePromise);
            } catch (_e) {
                break;
            }
            if (reqSeq !== this._fetchSeq || reqFrame !== this.currentFrame) {
                return;
            }
        }
        // If user edited this frame while we were waiting, never overwrite their newer local state
        if (st.editGen !== startGen) {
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
            return;
        }
        return fetch(`/getFrameAnnotations?video_uuid=${this.videoUuid}&frame_number=${reqFrame}`)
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
                // Edit blocked while this frame was loading: replay it on top of
                // the freshly loaded server version instead of discarding it.
                let replayJson = st.blockedEditJson || null;
                if (!replayJson && !isDismissRefetch) {
                    const canvasJson = JSON.stringify(this.annotations);
                    if (canvasJson !== startAnnotationsJson && canvasJson !== serverJson) {
                        replayJson = canvasJson;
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
                if (replayJson && replayJson !== serverJson) {
                    try {
                        const replayAnn = JSON.parse(replayJson);
                        if (replayAnn && typeof replayAnn === 'object' && !Array.isArray(replayAnn)) {
                            if (!replayAnn.objects) replayAnn.objects = [];
                            if (!replayAnn.classifications) replayAnn.classifications = [];
                            this.annotations = replayAnn;
                            this._canvasFrame = reqFrame;
                            this.history.push(JSON.parse(JSON.stringify(replayAnn)));
                            this.historyIndex = this.history.length - 1;
                            this.updateSidebarList();
                            this.render();
                            if (typeof window.showToast === 'function') {
                                window.showToast(`✅ Frame #${reqFrame} loaded; saving the edit you made while it was loading.`, 3500);
                            }
                            this.saveAnnotations(false);
                        }
                    } catch (_e) {}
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
                        window.showToast(`⚠️ Refresh failed for Frame #${reqFrame}; keeping unsaved local edits.`, 3500);
                    }
                    return; // Never wipe local edits because an earlier GET failed
                }
                console.error('[AnnotationCore] 加载标注数据失败:', err);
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
                        const detail = err && err.message ? `: ${err.message}` : '';
                        window.showToast(`❌ Failed to load Frame #${reqFrame}${detail}; your edit is kept and will be saved once loading succeeds.`, 4500);
                    }
                    return;
                }
                this.annotations = { objects: [], classifications: [] };
                this.history = [JSON.parse(JSON.stringify(this.annotations))];
                this.historyIndex = 0;
                this.updateSidebarList();
                this.render();
                if (typeof window.showToast === 'function') {
                    const detail = err && err.message ? `: ${err.message}` : '';
                    window.showToast(`❌ Failed to load Frame #${reqFrame}${detail}`, 4000);
                }
            });
    }

    saveAnnotations(recordHistory = true) {
        const frameNum = this.currentFrame;
        if (!this._saveQueue) this._saveQueue = new Set();
        if (!this._pendingSaves) this._pendingSaves = new Map();
        if (!this._failedSaves) this._failedSaves = new Map();
        if (!this._conflictSaves) this._conflictSaves = new Map();
        const st = this._getFrameState(frameNum);
        const contentJson = JSON.stringify(this.annotations);
        const canvasMismatch = (this._canvasFrame !== undefined && this._canvasFrame !== null && this._canvasFrame !== frameNum);
        if (!st.loaded || st.version == null || canvasMismatch) {
            // Stash a genuine edit made while the frame is not loaded (first
            // load / 409 reload / dismiss refetch / GET failure) so it can be
            // replayed once loading succeeds, instead of being discarded.
            // Content equal to the window baseline is not a new edit (e.g. an
            // autosave of the conflicted mine during the 409 reload).
            let stashed = false;
            if (!canvasMismatch) {
                if (contentJson !== st._notLoadedBaselineJson && contentJson !== st.lastSavedJson) {
                    st.blockedEditJson = contentJson;
                    stashed = true;
                } else if (contentJson === st._notLoadedBaselineJson) {
                    st.blockedEditJson = null;
                }
            }
            this._toastThrottled(`frame_not_loaded:${frameNum}:${stashed ? 'kept' : 'wait'}`,
                stashed
                    ? `⏳ Frame #${frameNum} is still loading; your edit is kept and will be saved once it loads.`
                    : `⏳ Frame #${frameNum} is still loading; please wait before saving.`, 3000);
            return Promise.resolve({ success: false, blocked: true, reason: 'frame_not_loaded' });
        }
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
        st.editGen += 1;
        const snapshot = {
            frameNumber: frameNum,
            annotationsJson: contentJson,
            editGen: st.editGen,
            expectedVersion: st.version ?? this.currentVersion
        };
        st.dirtySnapshot = snapshot;
        st.status = 'queued';
        st.lastError = null;
        this._syncSaveBadge();
        this._failedSaves.delete(frameNum);
        this._pendingSaves.set(frameNum, snapshot);
        this._saveQueue.add(frameNum);
        if (this._isSaving && this._savePumpPromise) {
            return this._savePumpPromise;
        }
        this._savePumpPromise = this._pumpSaveQueue();
        this._savePromise = this._savePumpPromise;
        return this._savePumpPromise;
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
                try {
                    const fetchOpts = {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    };
                    if (controller) fetchOpts.signal = controller.signal;
                    const res = await fetch('/saveFrameAnnotations', fetchOpts);
                    if (snapshot.fromConflictResolution && ((st.dismissedGen && st.dismissedGen >= snapshot.editGen) || (controller && controller.signal && controller.signal.aborted))) {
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
                    if (Array.isArray(data.warnings) && data.warnings.length && typeof window.showToast === 'function') {
                        window.showToast(`⚠️ ${data.warnings.join(' ')}`, 6000);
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
                    if (snapshot.fromConflictResolution && ((st.dismissedGen && st.dismissedGen >= snapshot.editGen) || (controller && controller.signal && controller.signal.aborted))) {
                        lastResult = { success: false, aborted: true, reason: 'dismissed' };
                        continue;
                    }
                    console.error('[AnnotationCore] 标注保存失败:', err);
                    st.status = 'failed';
                        this._syncSaveBadge();
                    st.lastError = String(err);
                    this._failedSaves.set(saveFrame, st.dirtySnapshot || snapshot);
                    this._pendingSaves.delete(saveFrame);
                    if (typeof window.showToast === 'function') {
                        window.showToast('❌ Annotation save failed! Check network or reload page.', 5000);
                    } else {
                        window.sysAlert('Annotation save failed, check network connection!', 'error');
                    }
                    lastResult = { success: false, error: err };
                } finally {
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
            return;
        }

        const objects = this.getSortedObjects();
        if (countSpan) countSpan.textContent = objects.length;

        listDiv.innerHTML = '';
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
            const delBtn = document.createElement('button');
            delBtn.className = 'btn btn-sm btn-danger py-0 px-2 ml-1';
            delBtn.innerHTML = '<i class="bi bi-trash"></i>';
            delBtn.onclick = (e) => {
                e.stopPropagation();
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
        if (typeof window.renderAttributePanel === 'function') {
            window.renderAttributePanel(this.getSelectedObject());
        }
    }

    render() {
        this._syncSaveBadge();
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.save();

        if (this.annotator && this.annotator.render) {
            this.annotator.render(this.ctx, this.annotations, this.selectedObjectId);
        }

        if (typeof window.suggestionBboxes !== 'undefined' && window.suggestionBboxes.length > 0) {
            const thresholdInput = document.getElementById('suggestion-threshold');
            const threshold = thresholdInput ? parseFloat(thresholdInput.value) : 0.5;
            window.suggestionBboxes.forEach((sug) => {
                if (sug.score >= threshold) {
                    let polyPoints = (this.annotationType === 'obb' && sug.obb && Array.isArray(sug.obb.corners) && sug.obb.corners.length >= 4)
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
                    if (this.annotationType !== 'obb' && sug.holes && sug.holes.length > 0) {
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
                    this.ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
                    this.ctx.lineWidth = this.screenToCanvasPx(1.5);
                    this.ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
                    this.ctx.fill('evenodd');
                    this.ctx.stroke();
                }
            });
        }

        if (typeof window.interactivePreviewBboxes !== 'undefined' && window.interactivePreviewBboxes.length > 0) {
            const thresholdInput = document.getElementById('result-threshold');
            const threshold = thresholdInput ? parseFloat(thresholdInput.value) : 0.5;
            window.interactivePreviewBboxes.forEach((res, index) => {
                if (res.score >= threshold) {
                    const useObbPreview = this.annotationType === 'obb' && res.obb && Array.isArray(res.obb.corners) && res.obb.corners.length >= 4;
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

                    if (useObbPreview && res.obb.orientation_axis && res.obb.orientation_axis.length >= 2) {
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

        if (typeof window.tempLamPolygon !== 'undefined' && window.tempLamPolygon) {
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
                    this.ctx.arc(p.x, p.y, pr, 0, Math.PI * 2);
                    this.ctx.fillStyle = p.label === 0 ? '#EF4444' : '#22C55E';
                    this.ctx.strokeStyle = '#ffffff';
                    this.ctx.lineWidth = lw;
                    this.ctx.fill();
                    this.ctx.stroke();
                    this.ctx.beginPath();
                    this.ctx.arc(p.x, p.y, pr + this.screenToCanvasPx(1), 0, Math.PI * 2);
                    this.ctx.strokeStyle = '#09090B';
                    this.ctx.lineWidth = this.screenToCanvasPx(1);
                    this.ctx.stroke();
                    this.ctx.restore();
                });
            }
        }

        if ((this.showCrosshair || window.isCrosshairEnabled) && this.currentMousePos) {
            this.ctx.save();
            this.ctx.lineWidth = this.screenToCanvasPx(1.0);
            const cd4 = this.screenToCanvasPx(4);
            this.ctx.setLineDash([cd4, cd4]);
            ['rgba(0, 0, 0, 0.45)', 'rgba(255, 255, 255, 0.75)'].forEach(style => {
                this.ctx.strokeStyle = style;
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