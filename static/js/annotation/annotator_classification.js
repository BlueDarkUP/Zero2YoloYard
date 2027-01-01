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

        this.renderSidebarTags();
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

    setClassification(className) {
        if (!this.core.annotations.classifications) {
            this.core.annotations.classifications = [];
        }

        className = (className || '').trim();
        if (!className) return;

        const idx = this.core.annotations.classifications.indexOf(className);
        let isAdding = false;
        if (idx !== -1) {
            this.core.annotations.classifications.splice(idx, 1);
            if (typeof window.showToast === 'function') {
                window.showToast(`🗑️ Removed [${className}]`, 1200);
            }
        } else {
            this.core.annotations.classifications.push(className);
            isAdding = true;
            if (typeof window.showToast === 'function') {
                window.showToast(`🏷️ Classified as [${className}]`, 1200);
            }
        }

        this.core.saveAnnotations();
        this.renderSidebarTags();
        this.core.render();

        if (isAdding && typeof window.triggerSpeedrunAutoNext === 'function') {
            window.triggerSpeedrunAutoNext();
        }
    }

    clearClassification() {
        this.core.annotations.classifications = [];
        this.core.saveAnnotations();
        this.renderSidebarTags();
        this.core.render();
        if (typeof window.showToast === 'function') {
            window.showToast(`🗑️ Cleared classification`, 1200);
        }
    }

    renderSidebarTags() {
        const container = $('#classification-tag-container');
        if (!container.length) return;

        const classes = this.getAvailableClasses();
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

    render(ctx, annotations) {
        // Classification capsule is frame-level state, not an object label:
        // DS-G10 does not subject it to canvas_label_display_mode 'never'.

        const classifications = annotations.classifications || [];
        const isLabeled = classifications.length > 0;

        ctx.save();

        const badgeX = this.core.screenToCanvasPx(16);
        const badgeY = this.core.screenToCanvasPx(16);
        const fontSize = Math.max(10, Math.round(this.core.screenToCanvasPx(13)));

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
