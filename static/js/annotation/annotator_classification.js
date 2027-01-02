// ClassificationAnnotator
class ClassificationAnnotator {
    constructor(core) {
        this.core = core;
        this.autoAdvance = true;

        this.initDOM();
        this.bindShortcuts();
    }

    initDOM() {
        const self = this;

        $(document).off('input', '#classification-search').on('input', '#classification-search', function() {
            const query = $(this).val().toLowerCase();
            $('#classification-tag-container .class-chip').each(function() {
                const label = $(this).data('class-name').toLowerCase();
                $(this).toggle(label.includes(query));
            });
        });

        $(document).off('click', '#classification-tag-container .keybind-chip-btn').on('click', '#classification-tag-container .keybind-chip-btn', function(e) {
            e.stopPropagation();
            e.preventDefault();
            const className = $(this).data('class-name');
            if (typeof window.triggerKeybindPrompt === 'function') {
                window.triggerKeybindPrompt(className);
            }
        });

        $(document).off('click', '#classification-tag-container .class-chip').on('click', '#classification-tag-container .class-chip', function(e) {
            if ($(e.target).hasClass('keybind-chip-btn')) return;
            const className = $(this).data('class-name');
            self.setClassification(className);
        });

        $(document).off('click', '#btn-copy-tags-prev').on('click', '#btn-copy-tags-prev', function () {
            if (self.core.copyFrameTagsToFrame) self.core.copyFrameTagsToFrame(-1);
        });
        $(document).off('click', '#btn-copy-tags-next').on('click', '#btn-copy-tags-next', function () {
            if (self.core.copyFrameTagsToFrame) self.core.copyFrameTagsToFrame(1);
        });
        $(document).off('click', '#btn-frame-attr-add').on('click', '#btn-frame-attr-add', async function () {
            const name = $('#frame-attr-name').val();
            const value = $('#frame-attr-value').val();
            if (await self.addFrameAttribute(name, value)) {
                $('#frame-attr-name').val('');
                $('#frame-attr-value').val('');
            } else if (!String(name || '').trim() && typeof window.showToast === 'function') {
                window.showToast('Enter an attribute name first.', 2000);
            }
        });

        this.renderSidebarTags();
        this.syncFrameAttributesPanel(true);
    }

    bindShortcuts() {
        // Keyboard owned by labelVideo single dispatcher (digits/custom keys/C -> setClassification/clear).
        // A second listener here toggled tags twice and auto-advanced (missed labels).
    }

    getAvailableClasses() {
        if (typeof window.availableClasses !== 'undefined' && Array.isArray(window.availableClasses) && window.availableClasses.length > 0) {
            return window.availableClasses;
        }
        const classes = [];
        $('#class-list li').each(function() {
            const cls = $(this).data('class-name');
            if (cls) classes.push(cls);
        });
        return classes;
    }

    // Frame-ready gate for chip clicks / clear (the keyboard path is
    // gated in labelVideo, the chip and clear button were not): tagging
    // the not-yet-loaded empty baseline would be replayed whole-frame
    // after load and wipe the server's classifications.
    frameReadyForEdit(actionLabel) {
        if (typeof this.core.guardFrameReady === 'function') {
            return this.core.guardFrameReady(actionLabel);
        }
        if (typeof this.core.isFrameReady === 'function' && !this.core.isFrameReady()) {
            if (typeof window.showToast === 'function') {
                window.showToast('⏳ Frame is still loading; wait for it to load before tagging.', 3000);
            }
            return false;
        }
        return true;
    }

    async setClassification(className) {
        className = (className || '').trim();
        if (!className) return false;
        if (!this.frameReadyForEdit('tag this frame')) return false;

        if (!this.core.annotations.classifications) {
            this.core.annotations.classifications = [];
        }
        const frameAtEdit = this.core.currentFrame;
        const idx = this.core.annotations.classifications.indexOf(className);
        let isAdding = false;
        if (idx !== -1) {
            this.core.annotations.classifications.splice(idx, 1);
        } else {
            this.core.annotations.classifications.push(className);
            isAdding = true;
        }

        this.renderSidebarTags();
        this.core.render();

        // A blocked/failed save must not be reported as tagged, and must
        // not auto-advance: flushSaves() alone cannot be trusted here
        // (a not-ready frame yields no failed/conflict blocker there),
        // so check the save result and frame readiness on this side.
        // The core already toasts the block/failure reason.
        let result;
        try {
            result = await this.core.saveAnnotations();
        } catch (_e) {
            return false;
        }
        if (result && (result.blocked || result.success === false)) return false;

        if (typeof window.showToast === 'function') {
            window.showToast(isAdding
                ? `🏷️ Classified as [${className}]`
                : `🗑️ Removed [${className}]`, 1200);
        }

        if (isAdding && this.core.currentFrame === frameAtEdit &&
            (typeof this.core.isFrameReady !== 'function' || this.core.isFrameReady()) &&
            typeof window.triggerSpeedrunAutoNext === 'function') {
            window.triggerSpeedrunAutoNext();
        }
        return true;
    }

    async clearClassification() {
        if (!this.core.annotations.classifications ||
            this.core.annotations.classifications.length === 0) return false;
        if (!this.frameReadyForEdit('clear the tag')) return false;
        this.core.annotations.classifications = [];
        this.renderSidebarTags();
        this.core.render();
        let result;
        try {
            result = await this.core.saveAnnotations();
        } catch (_e) {
            return false;
        }
        if (result && (result.blocked || result.success === false)) return false;
        if (typeof window.showToast === 'function') {
            window.showToast(`🗑️ Cleared classification`, 1200);
        }
        return true;
    }

    renderSidebarTags() {
        const container = $('#classification-tag-container');
        if (!container.length) return;

        const classes = this.getAvailableClasses();
        const countSpan = document.getElementById('classification-count');
        if (countSpan) countSpan.textContent = classes.length;
        const currentClasses = this.core.annotations.classifications || [];

        container.empty();

        if (classes.length === 0) {
            container.html('<div class="text-muted small">No classes configured. Add classes in the sidebar.</div>');
            return;
        }

        const escChip = (v) => String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#039;');
        classes.forEach((cls, idx) => {
            const isAssigned = currentClasses.includes(cls);
            let keyStr = (window.customKeybindings && window.customKeybindings[cls])
                ? window.customKeybindings[cls].toUpperCase()
                : ((idx < 9) ? String(idx + 1) : '');
            const shortcutNum = keyStr ? `[${keyStr}] ` : '';
            const chip = $(`
                <div tabindex="0" role="button" aria-pressed="${isAssigned}" class="class-chip px-3 py-2 border rounded text-truncate font-weight-bold ${isAssigned ? 'class-chip active border-warning' : 'bg-surface-secondary text-main'}"
                     data-class-name="${escChip(cls)}"
                     style="cursor: pointer; transition: none; font-size: 0.85rem; user-select: none; ">
                    <span class="opacity-75 mr-1 font-monospace keybind-chip-btn" data-class-name="${escChip(cls)}" style="font-size: 0.75rem; cursor: pointer;" title="Click to bind shortcut">${shortcutNum}</span>
                    <span>${escChip(cls)}</span>
                    ${isAssigned ? '<i class="bi bi-check-circle-fill ml-2 "></i>' : ''}
                </div>
            `);
            container.append(chip);
        });
        const q = ($('#classification-search').val() || '').toLowerCase();
        if (q) {
            $('#classification-tag-container .class-chip').each(function() {
                $(this).toggle(String($(this).data('class-name')).toLowerCase().includes(q));
            });
        }
    }

    // Frame-level attributes (annotations.attributes, persisted as
    // frame_attributes): key/value rows + add, saved through the
    // normal core save path.
    syncFrameAttributesPanel(force = false) {
        const list = document.getElementById('frame-attr-list');
        if (!list) return;
        const attrs = this.core.annotations.attributes || {};
        const signature = this.core.currentFrame + '|' + JSON.stringify(attrs);
        if (!force && this._frameAttrSignature === signature) return;
        this._frameAttrSignature = signature;
        const self = this;
        list.innerHTML = '';
        const keys = Object.keys(attrs);
        if (!keys.length) {
            const empty = document.createElement('div');
            empty.className = 'small text-muted font-monospace mb-2';
            empty.textContent = 'No frame attributes on this frame.';
            list.appendChild(empty);
        }
        keys.forEach(name => {
            const row = document.createElement('div');
            row.className = 'input-group input-group-sm mb-1';
            const label = document.createElement('div');
            label.className = 'input-group-prepend';
            const labelSpan = document.createElement('span');
            labelSpan.className = 'input-group-text font-monospace';
            labelSpan.textContent = name;
            label.appendChild(labelSpan);
            const input = document.createElement('input');
            input.type = 'text';
            input.className = 'form-control tool-input';
            input.value = attrs[name] === null || attrs[name] === undefined ? ''
                : (typeof attrs[name] === 'object' ? JSON.stringify(attrs[name])
                    : String(attrs[name]));
            input.setAttribute('aria-label', 'Frame attribute ' + name);
            input.onchange = () => {
                if (!self.frameReadyForEdit('edit frame attributes')) return;
                const current = self.core.annotations.attributes =
                    self.core.annotations.attributes || {};
                current[name] = self.coerceLikeValue(attrs[name], input.value);
                self._frameAttrSignature = null;
                self.core.saveAnnotations();
            };
            const append = document.createElement('div');
            append.className = 'input-group-append';
            const del = document.createElement('button');
            del.type = 'button';
            del.className = 'btn btn-outline-danger';
            del.innerHTML = '&times;';
            del.title = 'Remove attribute';
            del.onclick = () => {
                if (!self.frameReadyForEdit('edit frame attributes')) return;
                const current = self.core.annotations.attributes || {};
                delete current[name];
                if (!Object.keys(current).length) delete self.core.annotations.attributes;
                self.core.saveAnnotations();
                self.syncFrameAttributesPanel(true);
            };
            append.appendChild(del);
            row.appendChild(label);
            row.appendChild(input);
            row.appendChild(append);
            list.appendChild(row);
        });
    }

    // Editing a typed frame attribute keeps its type (number/bool/
    // JSON) instead of silently stringifying it.
    coerceLikeValue(original, text) {
        if (typeof original === 'number') {
            const n = Number(text);
            return Number.isFinite(n) && String(text).trim() !== '' ? n : text;
        }
        if (typeof original === 'boolean') {
            const t = String(text).trim().toLowerCase();
            if (['true', '1', 'yes', 'on'].includes(t)) return true;
            if (['false', '0', 'no', 'off'].includes(t)) return false;
            return text;
        }
        if (original && typeof original === 'object') {
            try { return JSON.parse(text); } catch (_e) { return text; }
        }
        return text;
    }

    async addFrameAttribute(name, value) {
        name = String(name || '').trim();
        if (!name) return false;
        if (!this.frameReadyForEdit('edit frame attributes')) return false;
        const attrs = this.core.annotations.attributes =
            this.core.annotations.attributes || {};
        if (Object.prototype.hasOwnProperty.call(attrs, name)) {
            if (typeof window.z2yConfirm !== 'function' ||
                !(await window.z2yConfirm(
                    'Frame attribute "' + name + '" already exists with value "' +
                    String(attrs[name]) + '". Overwrite it?'))) {
                return false;
            }
            if (!this.frameReadyForEdit('edit frame attributes')) return false;
        }
        attrs[name] = value === undefined ? '' : value;
        this.core.saveAnnotations();
        this.syncFrameAttributesPanel(true);
        return true;
    }

    render(ctx, annotations) {
        // labelDisplayMode 'never' hides every canvas label, capsule included.
        if (this.core.labelDisplayMode === 'never') return;

        const classifications = annotations.classifications || [];
        const isLabeled = classifications.length > 0;

        ctx.save();

        const badgeX = this.core.screenToCanvasPx(16);
        const badgeY = this.core.screenToCanvasPx(16);
        const fontSize = this.core.screenToCanvasPx(13);

        ctx.font = `600 ${fontSize}px "Inter", sans-serif`;

        const labelText = isLabeled
            ? `CLASS: [ ${classifications.join(', ')} ]`
            : `UNLABELED (Press 1-9 to tag)`;

        const textWidth = ctx.measureText(labelText).width;
        const paddingH = this.core.screenToCanvasPx(12);
        const paddingV = this.core.screenToCanvasPx(6);
        const boxW = textWidth + paddingH * 2;
        const boxH = fontSize + paddingV * 2;

        ctx.fillStyle = isLabeled ? 'rgba(21, 128, 61, 0.92)' : 'rgba(180, 83, 9, 0.92)';
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(badgeX, badgeY, boxW, boxH, this.core.screenToCanvasPx(6)) : ctx.rect(badgeX, badgeY, boxW, boxH);
        ctx.fill();

        ctx.fillStyle = '#FFFFFF';
        ctx.textBaseline = 'middle';
        ctx.fillText(labelText, badgeX + paddingH, badgeY + boxH / 2);

        ctx.restore();
    }
}
