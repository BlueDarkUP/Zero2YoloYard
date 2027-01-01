// SegmentationAnnotator
class SegmentationAnnotator {
    constructor(core) {
        this.core = core;
        this.currentPolygonPoints = [];
        this.currentHolePoints = [];
        this.hoverPoint = null;
        this.hoveredVertexIndex = null;
        this.draggedVertexIndex = null;
        this.draggedVertexTarget = null; // { ring: 'outer'|'hole', holeIndex: h, index: i }
        this.hoveredPolygonId = null;

        this.activeTool = 'manual';
        this.brushRadius = 15;
        this.isPainting = false;
        this.brushStrokePoints = [];

        this.isDraggingPolygon = false;
        this.polygonDragStartPoint = null;
        this.polygonInitialVertices = null;
        this.polygonInitialHoles = null;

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

            if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.activeTool === 'add_hole' && this.currentHolePoints.length >= 3) {
                    this.closeHole();
                } else {
                    this.closePolygon();
                }
            } else if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (this.isPainting) {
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
            } else if (e.key === 'Delete' || e.key === 'Backspace') {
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
                            if (selectedObj.polygon.length > 3) {
                                selectedObj.polygon.splice(this.hoveredVertexTarget.index, 1);
                                this.hoveredVertexTarget = null;
                                this.core.saveAnnotations();
                                this.core.render();
                                return;
                            }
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

    updateToolUI() {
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
            const selectedObj = this.core.annotations.objects ? this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId) : null;
            if (!selectedObj || selectedObj.type !== 'polygon') {
                this.activeTool = 'manual';
                this.updateToolUI();
                return;
            }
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
            if (this.activeTool === 'eraser') {
                let targetObj = null;
                const objects = this.core.annotations.objects || [];
                const r = this.brushRadius;
                for (let obj of objects) {
                    if (obj.type === 'polygon' && obj.polygon && obj.polygon.length >= 3) {
                        if (this.isPointInHollowPolygon([pt.x, pt.y], obj.polygon, obj.holes)) {
                            targetObj = obj;
                            break;
                        }
                        for (let v of obj.polygon) {
                            if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= r) {
                                targetObj = obj;
                                break;
                            }
                        }
                        if (targetObj) break;
                        if (obj.holes && obj.holes.length > 0) {
                            for (let hole of obj.holes) {
                                for (let v of hole) {
                                    if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= r) {
                                        targetObj = obj;
                                        break;
                                    }
                                }
                                if (targetObj) break;
                            }
                        }
                        if (targetObj) break;
                    }
                }
                if (targetObj) {
                    this.core.selectedObjectId = targetObj.id;
                    this.core.updateSidebarList();
                }
            } else if (this.activeTool === 'brush') {
                const currentClass = this.getSelectedClass();
                if (!currentClass) {
                    if (typeof window.showToast === 'function') {
                        window.showToast("Please select a Class from the right sidebar first!", 3000);
                    }
                    return;
                }
            }
            this.isPainting = true;
            this.brushStrokePoints = [[pt.x, pt.y]];
            this.core.render();
            return;
        }

        if (e.detail === 2) {
            this.closePolygon();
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
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj && selectedObj.polygon) {
                const hitRadius = this.px(10);
                for (let i = 0; i < selectedObj.polygon.length; i++) {
                    const v = selectedObj.polygon[i];
                    if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= hitRadius) {
                        this.draggedVertexTarget = { ring: 'outer', index: i };
                        return;
                    }
                }
                if (selectedObj.holes && selectedObj.holes.length > 0) {
                    for (let h = 0; h < selectedObj.holes.length; h++) {
                        const hole = selectedObj.holes[h];
                        for (let i = 0; i < hole.length; i++) {
                            const v = hole[i];
                            if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= hitRadius) {
                                this.draggedVertexTarget = { ring: 'hole', holeIndex: h, index: i };
                                return;
                            }
                        }
                    }
                }
            }
        }

        const objects = this.core.annotations.objects || [];
        for (let obj of objects) {
            if (obj.type === 'polygon' && obj.polygon) {
                if (this.isPointInHollowPolygon([pt.x, pt.y], obj.polygon, obj.holes)) {
                    this.core.selectedObjectId = obj.id;
                    this.isDraggingPolygon = true;
                    this.polygonDragStartPoint = { x: pt.x, y: pt.y };
                    this.polygonInitialVertices = obj.polygon.map(v => [v[0], v[1]]);
                    this.polygonInitialHoles = (obj.holes || []).map(h => h.map(v => [v[0], v[1]]));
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
        this.currentPolygonPoints = [[pt.x, pt.y]];
        this.core.render();
    }

    onMouseMove(pt, e) {
        this.hoverPoint = pt;

        if (this.isPainting) {
            this.brushStrokePoints.push([pt.x, pt.y]);
            this.core.render();
            return;
        }

        if (this.draggedVertexTarget !== null && this.core.selectedObjectId) {
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj) {
                if (this.draggedVertexTarget.ring === 'outer' && selectedObj.polygon) {
                    selectedObj.polygon[this.draggedVertexTarget.index] = [pt.x, pt.y];
                    this.core.render();
                    return;
                } else if (this.draggedVertexTarget.ring === 'hole' && selectedObj.holes) {
                    const hole = selectedObj.holes[this.draggedVertexTarget.holeIndex];
                    if (hole) {
                        hole[this.draggedVertexTarget.index] = [pt.x, pt.y];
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
                this.core.render();
                return;
            }
        }

        if (!this.isDraggingPolygon && !this.draggedVertexTarget && this.core.selectedObjectId) {
            const prevHover = this.hoveredVertexTarget;
            this.hoveredVertexTarget = null;
            const selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);
            if (selectedObj && selectedObj.polygon) {
                const hitRadius = this.px(10);
                for (let i = 0; i < selectedObj.polygon.length; i++) {
                    const v = selectedObj.polygon[i];
                    if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= hitRadius) {
                        this.hoveredVertexTarget = { ring: 'outer', index: i };
                        break;
                    }
                }
                if (!this.hoveredVertexTarget && selectedObj.holes && selectedObj.holes.length > 0) {
                    for (let h = 0; h < selectedObj.holes.length; h++) {
                        const hole = selectedObj.holes[h];
                        for (let i = 0; i < hole.length; i++) {
                            const v = hole[i];
                            if (Math.hypot(pt.x - v[0], pt.y - v[1]) <= hitRadius) {
                                this.hoveredVertexTarget = { ring: 'hole', holeIndex: h, index: i };
                                break;
                            }
                        }
                        if (this.hoveredVertexTarget) break;
                    }
                }
            }
            if (JSON.stringify(prevHover) !== JSON.stringify(this.hoveredVertexTarget)) {
                this.core.render();
            }
        }

        if (this.currentPolygonPoints.length > 0 || this.currentHolePoints.length > 0) {
            this.core.render();
        }
    }

    onMouseUp(pt, e) {
        if (this.isPainting) {
            this.isPainting = false;
            this.finishBrushStroke();
            this.brushStrokePoints = [];
            this.core.saveAnnotations();
            this.core.render();
            return;
        }

        if (this.draggedVertexTarget !== null) {
            this.draggedVertexTarget = null;
            this.core.saveAnnotations();
            this.core.render();
        }

        if (this.isDraggingPolygon) {
            this.isDraggingPolygon = false;
            this.polygonDragStartPoint = null;
            this.polygonInitialVertices = null;
            this.polygonInitialHoles = null;
            this.core.saveAnnotations();
            this.core.render();
        }
    }

    finishBrushStroke() {
        if (!this.brushStrokePoints || this.brushStrokePoints.length === 0) return;
        if (!this.core.image) return;

        const imgW = this.core.image.naturalWidth;
        const imgH = this.core.image.naturalHeight;
        const currentClass = this.getSelectedClass() || 'object';
        const r = this.brushRadius;

        const offCanvas = document.createElement('canvas');
        offCanvas.width = imgW;
        offCanvas.height = imgH;
        const ctx = offCanvas.getContext('2d');

        let minX = imgW, minY = imgH, maxX = 0, maxY = 0;
        for (let p of this.brushStrokePoints) {
            minX = Math.min(minX, Math.floor(p[0] - r - 5));
            minY = Math.min(minY, Math.floor(p[1] - r - 5));
            maxX = Math.max(maxX, Math.ceil(p[0] + r + 5));
            maxY = Math.max(maxY, Math.ceil(p[1] + r + 5));
        }

        let selectedObj = this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId);

        if (this.activeTool === 'eraser') {
            if (!selectedObj || !selectedObj.polygon || selectedObj.polygon.length < 3) return;
        }

        if (selectedObj && selectedObj.polygon && selectedObj.polygon.length >= 3) {
            for (let p of selectedObj.polygon) {
                minX = Math.min(minX, Math.floor(p[0] - 5));
                minY = Math.min(minY, Math.floor(p[1] - 5));
                maxX = Math.max(maxX, Math.ceil(p[0] + 5));
                maxY = Math.max(maxY, Math.ceil(p[1] + 5));
            }
        }
        minX = Math.max(0, minX); minY = Math.max(0, minY);
        maxX = Math.min(imgW - 1, maxX); maxY = Math.min(imgH - 1, maxY);

        if (selectedObj && selectedObj.polygon && selectedObj.polygon.length >= 3) {
            ctx.beginPath();
            ctx.moveTo(selectedObj.polygon[0][0], selectedObj.polygon[0][1]);
            for (let i = 1; i < selectedObj.polygon.length; i++) {
                ctx.lineTo(selectedObj.polygon[i][0], selectedObj.polygon[i][1]);
            }
            ctx.closePath();
            if (selectedObj.holes && selectedObj.holes.length > 0) {
                for (let hole of selectedObj.holes) {
                    if (hole && hole.length >= 3) {
                        ctx.moveTo(hole[0][0], hole[0][1]);
                        for (let i = 1; i < hole.length; i++) {
                            ctx.lineTo(hole[i][0], hole[i][1]);
                        }
                        ctx.closePath();
                    }
                }
            }
            ctx.fillStyle = '#ffffff';
            ctx.fill('evenodd');
        }

        ctx.save();
        if (this.activeTool === 'eraser') {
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

        let { boundary, holes } = this.extractContoursAndHoles(ctx, minX, minY, maxX, maxY, imgW, imgH);
        if (boundary.length < 3) {
            if (this.activeTool === 'eraser' && selectedObj) {
                const idx = this.core.annotations.objects.findIndex(o => o.id === selectedObj.id);
                if (idx >= 0) this.core.annotations.objects.splice(idx, 1);
                this.core.selectedObjectId = null;
                this.core.updateSidebarList();
            }
            return;
        }

        boundary = this.simplifyPolygonRDP(boundary, 1.8);
        if (boundary.length < 3) return;
        holes = holes.map(h => this.simplifyPolygonRDP(h, 1.8)).filter(h => h.length >= 3);

        if (selectedObj && (this.activeTool === 'brush' || this.activeTool === 'eraser')) {
            selectedObj.polygon = boundary;
            selectedObj.holes = holes;
        } else if (this.activeTool === 'brush') {
            const polyObj = {
                id: 'poly_' + Date.now(),
                type: 'polygon',
                label: currentClass,
                polygon: boundary,
                holes: holes
            };
            this.core.annotations.objects.push(polyObj);
            this.core.selectedObjectId = polyObj.id;
        }
    }

    extractContoursAndHoles(ctx, minX, minY, maxX, maxY, w, h) {
        const imgData = ctx.getImageData(0, 0, w, h);
        const data = imgData.data;
        const isSolid = (x, y) => {
            if (x < 0 || y < 0 || x >= w || y >= h) return false;
            return data[(y * w + x) * 4 + 3] > 128;
        };

        let startX = -1, startY = -1;
        outerLoop: for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                if (isSolid(x, y)) {
                    startX = x; startY = y;
                    break outerLoop;
                }
            }
        }
        if (startX === -1) return { boundary: [], holes: [] };

        const boundary = this.traceContour((x, y) => isSolid(x, y), startX, startY, w, h);
        if (boundary.length < 3) return { boundary: [], holes: [] };

        const holes = [];
        const visited = new Uint8Array(w * h);

        for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                const idx = y * w + x;
                if (!visited[idx] && !isSolid(x, y) && this.isPointInPolygon([x, y], boundary)) {
                    const comp = [];
                    const queue = [[x, y]];
                    visited[idx] = 1;
                    let touchesBorder = false;

                    let qHead = 0;
                    while (qHead < queue.length) {
                        const [cx, cy] = queue[qHead++];
                        comp.push([cx, cy]);

                        const neighbors = [
                            [cx + 1, cy], [cx - 1, cy],
                            [cx, cy + 1], [cx, cy - 1]
                        ];
                        for (let [nx, ny] of neighbors) {
                            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                                touchesBorder = true;
                                continue;
                            }
                            const nIdx = ny * w + nx;
                            if (!visited[nIdx] && !isSolid(nx, ny)) {
                                visited[nIdx] = 1;
                                queue.push([nx, ny]);
                            }
                        }
                    }

                    if (!touchesBorder && comp.length >= 8) {
                        let hStartX = comp[0][0], hStartY = comp[0][1];
                        for (let p of comp) {
                            if (p[1] < hStartY || (p[1] === hStartY && p[0] < hStartX)) {
                                hStartX = p[0];
                                hStartY = p[1];
                            }
                        }
                        const holeBoundary = this.traceContour((px, py) => !isSolid(px, py), hStartX, hStartY, w, h);
                        if (holeBoundary.length >= 3) {
                            holes.push(holeBoundary);
                        }
                    }
                }
            }
        }

        return { boundary, holes };
    }

    traceContour(predicate, startX, startY, w, h) {
        const boundary = [];
        let currX = startX, currY = startY;
        const dirs = [
            [0, -1], [1, -1], [1, 0], [1, 1],
            [0, 1], [-1, 1], [-1, 0], [-1, -1]
        ];
        let backDir = 6;
        let stepCount = 0;
        const maxSteps = (w + h) * 4;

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
            if (!foundNext) break;
            stepCount++;
        } while ((currX !== startX || currY !== startY) && stepCount < maxSteps);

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
                    if (selectedObj.polygon.length > 3) {
                        selectedObj.polygon.splice(this.hoveredVertexTarget.index, 1);
                        this.hoveredVertexTarget = null;
                        this.core.saveAnnotations();
                        this.core.render();
                        return;
                    }
                }
            }
        }
    }

    closePolygon() {
        if (this.currentPolygonPoints.length < 3) return;

        const currentClass = this.getSelectedClass() || 'object';
        const polyObj = {
            id: 'poly_' + Date.now(),
            type: 'polygon',
            label: currentClass,
            polygon: [...this.currentPolygonPoints]
        };

        this.core.annotations.objects.push(polyObj);
        this.core.selectedObjectId = polyObj.id;
        this.currentPolygonPoints = [];

        this.core.saveAnnotations();
        this.core.render();
    }

    closeHole() {
        if (this.currentHolePoints.length < 3) return;
        const selectedObj = this.core.annotations.objects ? this.core.annotations.objects.find(o => o.id === this.core.selectedObjectId) : null;
        if (!selectedObj || selectedObj.type !== 'polygon') return;

        selectedObj.holes = selectedObj.holes || [];
        selectedObj.holes.push([...this.currentHolePoints]);
        this.currentHolePoints = [];
        this.activeTool = 'manual';
        this.updateToolUI();

        this.core.saveAnnotations();
        this.core.render();
        if (typeof window.showToast === 'function') {
            window.showToast("Interior hole added to polygon!", 2000);
        }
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
        const objects = annotations.objects || [];

        if ((this.activeTool === 'brush' || this.activeTool === 'eraser') && this.hoverPoint) {
            const radiusOnScreen = this.brushRadius;
            ctx.save();
            ctx.beginPath();
            ctx.arc(this.hoverPoint.x, this.hoverPoint.y, radiusOnScreen, 0, 2 * Math.PI);
            ctx.strokeStyle = (this.activeTool === 'brush') ? '#F1F5F9' : '#EF4444';
            ctx.lineWidth = this.px(1.5);
            ctx.fillStyle = (this.activeTool === 'brush') ? 'rgba(241, 245, 249, 0.12)' : 'rgba(239, 68, 68, 0.14)';
            ctx.fill();
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(this.hoverPoint.x, this.hoverPoint.y, this.px(2), 0, 2 * Math.PI);
            ctx.fillStyle = (this.activeTool === 'brush') ? '#F1F5F9' : '#EF4444';
            ctx.fill();
            ctx.restore();
        }

        if (this.isPainting && this.brushStrokePoints.length > 0) {
            ctx.save();
            ctx.beginPath();
            ctx.lineWidth = (this.brushRadius * 2);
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
                        for (let i = 1; i < hole.length; i++) {
                            ctx.lineTo(hole[i][0], hole[i][1]);
                        }
                        ctx.closePath();
                    }
                }
            }

            ctx.fillStyle = this.core.colorWithAlpha(classColor, isDragging ? Math.min(0.60, this.core.maskOpacity + 0.05) : (isSelected ? Math.min(0.55, this.core.maskOpacity) : (isHovered ? this.core.fillAlphaForState('hover') : this.core.fillAlphaForState('default'))));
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
                const fontSize = Math.max(10, Math.round(this.px(11)));
                ctx.save();
                ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
                const tw = ctx.measureText(labelText).width;
                const padX = this.px(5), tagH = fontSize + this.px(4);
                const lx = obj.polygon[0][0], ly = Math.max(tagH, obj.polygon[0][1]);
                ctx.fillStyle = isSelected ? '#FFFFFF' : classColor;
                ctx.fillRect(lx, ly - tagH, tw + padX * 2, tagH);
                ctx.fillStyle = '#09090B';
                ctx.fillText(labelText, lx + padX, ly - this.px(3));
                ctx.restore();
            }

            if (isSelected) {
                const nodeRadius = this.px((this.core && this.core.pointRadius) ? this.core.pointRadius : 4);
                for (let i = 0; i < obj.polygon.length; i++) {
                    const pt = obj.polygon[i];
                    const isHovered = this.hoveredVertexTarget && this.hoveredVertexTarget.ring === 'outer' && this.hoveredVertexTarget.index === i;
                    ctx.fillStyle = isHovered ? '#38bdf8' : '#ffffff';
                    ctx.strokeStyle = isHovered ? '#ffffff' : '#09090b';
                    ctx.lineWidth = this.px(isHovered ? 2.5 : 1.5);

                    ctx.beginPath();
                    ctx.arc(pt[0], pt[1], isHovered ? nodeRadius * 1.4 : nodeRadius, 0, 2 * Math.PI);
                    ctx.fill();
                    ctx.stroke();
                }

                if (obj.holes && obj.holes.length > 0) {
                    for (let h = 0; h < obj.holes.length; h++) {
                        const hole = obj.holes[h];
                        for (let i = 0; i < hole.length; i++) {
                            const pt = hole[i];
                            const isHovered = this.hoveredVertexTarget && this.hoveredVertexTarget.ring === 'hole' && this.hoveredVertexTarget.holeIndex === h && this.hoveredVertexTarget.index === i;
                            ctx.fillStyle = isHovered ? '#fbbf24' : '#f87171';
                            ctx.strokeStyle = isHovered ? '#ffffff' : '#09090b';
                            ctx.lineWidth = this.px(isHovered ? 2.5 : 1.5);

                            ctx.beginPath();
                            ctx.arc(pt[0], pt[1], isHovered ? nodeRadius * 1.4 : nodeRadius, 0, 2 * Math.PI);
                            ctx.fill();
                            ctx.stroke();
                        }
                    }
                }
            }
        }

        if (this.currentPolygonPoints.length > 0) {
            ctx.beginPath();
            ctx.moveTo(this.currentPolygonPoints[0][0], this.currentPolygonPoints[0][1]);
            for (let i = 1; i < this.currentPolygonPoints.length; i++) {
                ctx.lineTo(this.currentPolygonPoints[i][0], this.currentPolygonPoints[i][1]);
            }
            if (this.hoverPoint) {
                ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y);
            }
            ctx.strokeStyle = '#38BDF8';
            ctx.lineWidth = this.px(2.0);
            ctx.setLineDash([this.px(6), this.px(4)]);
            ctx.stroke();
            ctx.setLineDash([]);

            const nodeRadius = this.px(5.0);
            for (let i = 0; i < this.currentPolygonPoints.length; i++) {
                const pt = this.currentPolygonPoints[i];
                ctx.fillStyle = (i === 0) ? '#22C55E' : '#38BDF8';
                ctx.beginPath();
                ctx.arc(pt[0], pt[1], nodeRadius, 0, 2 * Math.PI);
                ctx.fill();
            }
        }

        if (this.currentHolePoints && this.currentHolePoints.length > 0) {
            ctx.beginPath();
            ctx.moveTo(this.currentHolePoints[0][0], this.currentHolePoints[0][1]);
            for (let i = 1; i < this.currentHolePoints.length; i++) {
                ctx.lineTo(this.currentHolePoints[i][0], this.currentHolePoints[i][1]);
            }
            if (this.hoverPoint) {
                ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y);
            }
            ctx.strokeStyle = '#f87171';
            ctx.lineWidth = this.px(2.0);
            ctx.setLineDash([this.px(6), this.px(4)]);
            ctx.stroke();
            ctx.setLineDash([]);

            const nodeRadius = this.px(4.5);
            for (let i = 0; i < this.currentHolePoints.length; i++) {
                const pt = this.currentHolePoints[i];
                ctx.fillStyle = (i === 0) ? '#22C55E' : '#F87171';
                ctx.beginPath();
                ctx.arc(pt[0], pt[1], nodeRadius, 0, 2 * Math.PI);
                ctx.fill();
            }
        }
    }
}
