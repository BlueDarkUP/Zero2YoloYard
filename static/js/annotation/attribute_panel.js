// AttributePanel — CVAT-style per-object attributes (occluded, OCR text, custom) + z-order
(function () {
    window.attributeSchemas = window.attributeSchemas || {};
    window.defaultAttributeSchema = window.defaultAttributeSchema || [
        { name: 'ocr_text', label: 'OCR Text', input_type: 'text', default_value: '', values: [], mutable: true }
    ];
    window._pendingSchemaFields = window._pendingSchemaFields || {};

    function getCore() { return window.annotationCore || null; }

    // Render bookkeeping so edit handlers can avoid rendering the panel
    // twice (core.updateSidebarList already re-renders it; a second
    // render rebuilds every input and drops focus).
    let panelRenderSeq = 0;
    let panelObjectId = null;

    function refreshPanelAfterEdit(core, target) {
        const seqBefore = panelRenderSeq;
        if (core && core.updateSidebarList) core.updateSidebarList();
        if (panelRenderSeq === seqBefore) {
            window.renderAttributePanel(target);
        }
    }

    // The panel acts on the object it was rendered for, resolved by id in
    // the current frame — never on whatever happens to be selected now.
    function resolvePanelObject(panelObj) {
        const core = getCore();
        if (!core || !panelObj) return null;
        const objects = (core.annotations && core.annotations.objects) || [];
        return objects.find(o => o.id === panelObj.id) || null;
    }

    function getSchema(label) {
        const schema = window.attributeSchemas[label];
        const base = Array.isArray(schema) ? schema.slice() : window.defaultAttributeSchema.slice();
        const pending = window._pendingSchemaFields[label] || [];
        pending.forEach(p => {
            const idx = base.findIndex(x => x.name === p.name);
            if (idx >= 0) base[idx] = p;
            else base.push(p);
        });
        return base;
    }

    function inferType(value) {
        if (typeof value === 'boolean') return 'checkbox';
        if (typeof value === 'number') return 'number';
        return 'text';
    }

    const RESERVED_ATTR_NAMES = ['occluded', 'z_order'];

    // Every panel edit is frame-gated like canvas edits: editing the
    // not-yet-loaded baseline would replay whole-frame and wipe the
    // server's objects.
    function guardPanelEdit(actionLabel) {
        const core = getCore();
        if (!core) return false;
        if (typeof core.guardFrameReady === 'function') {
            return core.guardFrameReady(actionLabel || 'edit attributes');
        }
        if (typeof core.isFrameReady === 'function' && !core.isFrameReady()) {
            if (typeof window.showToast === 'function') {
                window.showToast('Frame is still loading; wait for it to load before editing attributes.', 3000);
            }
            return false;
        }
        return true;
    }

    function coerce(type, value) {
        if (type === 'checkbox') return !!value;
        if (type === 'number') {
            const n = parseFloat(value);
            return Number.isFinite(n) ? n : null;
        }
        return value;
    }

    window.loadAttributeSchemas = function (videoUuid) {
        if (!videoUuid) return;
        $.get('/api/classes/attributes', { video_uuid: videoUuid }, function (res) {
            if (!res || !res.success) { if (window.sysAlert) sysAlert('Failed to load attribute schema.', 'warning'); return; }
            window.attributeSchemas = res.schemas || {};
            window.defaultAttributeSchema = res.default_schema || window.defaultAttributeSchema;
            const core = getCore();
            if (core && typeof window.renderAttributePanel === 'function') {
                window.renderAttributePanel(core.getSelectedObject ? core.getSelectedObject() : null);
            }
        }).fail(function () { if (window.sysAlert) sysAlert('Failed to load attribute schema.', 'warning'); });
    };

    function addFieldRow(container, panelObj, label, name, type, value, options, onRemove, rowOpts) {
        const group = $('<div class="form-group mb-2"></div>');
        const header = $('<div class="d-flex justify-content-between align-items-center mb-1"></div>');
        const lab = $('<label class="small font-weight-bold text-muted font-monospace mb-0"></label>')
            .text((label || name) + '  [' + (name || '') + ']');
        header.append(lab);
        const remove = $('<button type="button" class="btn btn-xs btn-link text-danger p-0"></button>')
            .attr('title', (rowOpts && rowOpts.removeTitle) || 'Remove field')
            .html('&times;');
        remove.on('click', onRemove);
        header.append(remove);
        group.append(header);

        let input;
        if (type === 'checkbox') {
            const wrap = $('<div class="custom-control custom-switch"></div>');
            input = $('<input type="checkbox" class="custom-control-input">')
                .attr('id', 'attr-' + name.replace(/[^a-zA-Z0-9_-]/g, '_') + '-' + Math.random().toString(36).slice(2, 6));
            input.prop('checked', !!value);
            const lab2 = $('<label class="custom-control-label small"></label>').attr('for', input.attr('id')).text('enabled');
            wrap.append(input).append(lab2);
            group.append(wrap);
        } else if (type === 'select' || type === 'radio') {
            input = $('<select class="form-control form-control-sm tool-input"></select>');
            input.append($('<option value=""></option>').text('-- select --'));
            const vals = (options || []).slice();
            if (value !== undefined && value !== null && !vals.includes(String(value))) vals.push(String(value));
            vals.forEach(v => input.append($('<option></option>').attr('value', v).text(v)));
            input.val(value === undefined || value === null ? '' : String(value));
            group.append(input);
        } else {
            input = $('<input type="' + (type === 'number' ? 'number' : 'text') + '" class="form-control form-control-sm tool-input">');
            input.val(value === undefined || value === null ? '' : value);
            group.append(input);
        }
        input.attr('data-attr-field', name);
        if (rowOpts && rowOpts.readOnly) {
            input.prop('disabled', true)
                .attr('title', 'Read-only field (mutable: false in the class schema)');
        }
        input.on('change', function () {
            const core = getCore();
            const obj = resolvePanelObject(panelObj);
            if (!obj) return;
            if (!guardPanelEdit('edit attributes')) {
                window.renderAttributePanel(obj);
                return;
            }
            const parsed = coerce(type, type === 'checkbox' ? this.checked : input.val());
            obj.attributes = obj.attributes || {};
            obj.attributes[name] = parsed;
            if (core && core.saveAnnotations) core.saveAnnotations();
            if (core && core.render) core.render();
            if (core && core.updateSidebarList && type !== 'text') core.updateSidebarList();
        });
        container.append(group);
    }

    window.renderAttributePanel = function (obj) {
        const panel = document.getElementById('attribute-panel');
        if (!panel) return;
        panelRenderSeq++;
        // Preserve focus (and in-progress typing) across the rebuild:
        // remember the focused panel control by id / attribute field,
        // then restore focus, value, and caret on its replacement.
        let focusState = null;
        const active = document.activeElement;
        // Only for a re-render of the same object: carrying typed text
        // across to a different object's panel would corrupt its field.
        if (obj && panelObjectId === obj.id && active && panel.contains(active)) {
            const field = active.getAttribute && active.getAttribute('data-attr-field');
            if (active.id || field) {
                focusState = {
                    id: active.id || null,
                    field: field,
                    value: ('value' in active) ? active.value : null,
                    selectionStart: (typeof active.selectionStart === 'number') ? active.selectionStart : null,
                    selectionEnd: (typeof active.selectionEnd === 'number') ? active.selectionEnd : null
                };
            }
        }
        const restoreFocus = () => {
            if (!focusState) return;
            let el = null;
            if (focusState.id) el = document.getElementById(focusState.id);
            if (!el && focusState.field) {
                el = panel.querySelector('[data-attr-field="' +
                    String(focusState.field).replace(/"/g, '\\"') + '"]');
            }
            if (!el || typeof el.focus !== 'function') return;
            // Only restore a typed value into text-like inputs; selects
            // and checkboxes take the freshly rendered state.
            if (focusState.value !== null && el.tagName === 'INPUT' &&
                (el.type === 'text' || el.type === 'number')) {
                el.value = focusState.value;
            }
            el.focus();
            if (focusState.selectionStart !== null && typeof el.setSelectionRange === 'function') {
                try { el.setSelectionRange(focusState.selectionStart, focusState.selectionEnd); } catch (_e) {}
            }
        };
        const empty = $('#attribute-panel-empty');
        const body = $('#attribute-panel-body');
        const delBtn = $('#attribute-delete-object');
        if (!obj) {
            panelObjectId = null;
            empty.show(); body.hide(); delBtn.prop('disabled', true);
            return;
        }
        panelObjectId = obj.id;
        empty.hide(); body.show(); delBtn.prop('disabled', false);
        $('#attribute-object-title').text((obj.label || 'object') + ' · ' + String(obj.id || '').slice(0, 18));
        $('#attribute-object-type').text((obj.type || 'bbox').toUpperCase());

        const occluded = $('#attribute-occluded');
        occluded.off('change').prop('checked', !!obj.occluded);
        occluded.on('change', function () {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            if (!guardPanelEdit('edit attributes')) {
                window.renderAttributePanel(target);
                return;
            }
            target.occluded = this.checked;
            core.saveAnnotations(); refreshPanelAfterEdit(core, target); core.render();
        });

        const zInput = $('#attribute-zorder');
        zInput.off('change').val(obj.z_order === undefined || obj.z_order === null ? 0 : obj.z_order);
        zInput.on('change', function () {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            if (!guardPanelEdit('edit attributes')) {
                window.renderAttributePanel(target);
                return;
            }
            const value = parseInt(this.value, 10);
            target.z_order = Number.isFinite(value) ? value : 0;
            // No two objects share a layer: objects that held the
            // requested z (or a cascade target) shift up by one.
            const objects = (core.annotations && core.annotations.objects) || [];
            const taken = new Map();
            objects.forEach(o => {
                if (o !== target) {
                    const z = Number(o.z_order);
                    taken.set(Number.isFinite(z) ? z : 0, o);
                }
            });
            let z = target.z_order;
            while (taken.has(z)) {
                const other = taken.get(z);
                taken.delete(z);
                z += 1;
                other.z_order = z;
            }
            core.saveAnnotations(); refreshPanelAfterEdit(core, target); core.render();
        });

        const reorderPanelObject = (action) => {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            // Frame-ready guard first: if reorder would be refused, the
            // selection must not change as a side effect.
            if (typeof core.guardFrameReady === 'function' &&
                !core.guardFrameReady('reorder objects')) return;
            if (typeof core.guardFrameReady !== 'function' &&
                typeof core.isFrameReady === 'function' && !core.isFrameReady()) return;
            core.selectedObjectId = target.id;
            core.reorderSelected(action);
        };
        $('#attribute-z-back').off('click').on('click', function () { reorderPanelObject('back'); });
        $('#attribute-z-forward').off('click').on('click', function () { reorderPanelObject('forward'); });
        $('#attribute-z-front').off('click').on('click', function () { reorderPanelObject('front'); });

        const fields = $('#attribute-fields').empty();
        const schema = getSchema(obj.label);
        const schemaNames = new Set(schema.map(s => s.name));
        const current = obj.attributes || {};
        schema.forEach(spec => {
            const name = spec.name;
            if (!name) return;
            const hasValue = Object.prototype.hasOwnProperty.call(current, name);
            const value = hasValue ? current[name] : spec.default_value;
            const isPending = (window._pendingSchemaFields[obj.label] || [])
                .some(p => p.name === name);
            addFieldRow(fields, obj,
                (spec.label || name) + (hasValue ? '' : ' (default)'),
                name, spec.input_type || 'text', value,
                spec.values || [], function () {
                    const core = getCore(); const target = resolvePanelObject(obj);
                    if (!target) return;
                    if (!guardPanelEdit('edit attributes')) return;
                    target.attributes = target.attributes || {};
                    delete target.attributes[name];
                    if (isPending) {
                        // Unsaved field definition: removing drops it.
                        const list = window._pendingSchemaFields[target.label] || [];
                        window._pendingSchemaFields[target.label] =
                            list.filter(p => p.name !== name);
                    }
                    // A saved schema field stays defined for the class;
                    // this only clears this object's value back to the
                    // schema default (it is not stored until edited).
                    core.saveAnnotations(); refreshPanelAfterEdit(core, target); core.render();
                }, {
                    readOnly: spec.mutable === false,
                    removeTitle: isPending
                        ? 'Remove unsaved field'
                        : 'Clear value (field stays in the class schema)'
                });
        });
        // Preserve attributes that came from importers but are not in the schema yet.
        Object.keys(current).forEach(name => {
            if (schemaNames.has(name)) return;
            addFieldRow(fields, obj, name, name, inferType(current[name]), current[name], [], function () {
                const core = getCore(); const target = resolvePanelObject(obj);
                if (!target) return;
                if (!guardPanelEdit('edit attributes')) return;
                target.attributes = target.attributes || {};
                delete target.attributes[name];
                core.saveAnnotations(); refreshPanelAfterEdit(core, target); core.render();
            });
        });
        if (!fields.children().length) {
            fields.append($('<div class="small text-muted font-monospace mb-2"></div>')
                .text('No custom fields for this class yet. Use ADD below.'));
        }

        $('#attribute-add-field').off('click').on('click', async function () {
            const core = getCore(); const target = resolvePanelObject(obj);
            if (!target) return;
            if (!guardPanelEdit('edit attributes')) return;
            const name = ($('#attribute-new-name').val() || '').trim();
            const type = $('#attribute-new-type').val() || 'text';
            let raw = $('#attribute-new-value').val() || '';
            if (!name) { if (typeof window.showToast === 'function') window.showToast('Enter an attribute name first.', 1800); return; }
            if (RESERVED_ATTR_NAMES.includes(name)) {
                if (typeof window.showToast === 'function') {
                    window.showToast('"' + name + '" is a built-in field above; pick another attribute name.', 3000);
                }
                return;
            }
            const values = type === 'select' || type === 'radio' ? String(raw).split(',').map(v => v.trim()).filter(Boolean) : [];
            if ((type === 'select' || type === 'radio') && !values.length) {
                if (typeof window.showToast === 'function') window.showToast('Enter comma-separated options for a ' + type + ' field.', 2600);
                return;
            }
            let defaultValue;
            if (type === 'checkbox') {
                defaultValue = ['1', 'true', 'yes', 'on'].includes(String(raw).trim().toLowerCase());
            } else if (type === 'number') {
                defaultValue = String(raw).trim() === '' ? 0 : Number(raw);
                if (!Number.isFinite(defaultValue)) {
                    if (typeof window.showToast === 'function') window.showToast('Default value must be a number for a number field.', 2600);
                    return;
                }
            } else {
                defaultValue = values.length ? values[0] : raw;
            }
            target.attributes = target.attributes || {};
            const schemaHas = getSchema(target.label).some(x => x.name === name);
            const valueHas = Object.prototype.hasOwnProperty.call(target.attributes, name);
            if (schemaHas || valueHas) {
                if (typeof window.z2yConfirm !== 'function' ||
                    !(await window.z2yConfirm(
                        'Attribute "' + name + '" already exists' +
                        (valueHas ? ' with value "' + String(target.attributes[name]) + '"' : ' in the class schema') +
                        '. Overwrite it?'))) {
                    return;
                }
                // Confirming may have taken time: re-resolve and re-guard.
                const fresh = resolvePanelObject(obj);
                if (!fresh || !guardPanelEdit('edit attributes')) return;
            }
            target.attributes[name] = defaultValue;
            const pending = window._pendingSchemaFields[target.label] = window._pendingSchemaFields[target.label] || [];
            const spec = { name: name, label: name, input_type: type, default_value: defaultValue, values: values, mutable: true };
            const pendingIdx = pending.findIndex(p => p.name === name);
            if (pendingIdx >= 0) pending[pendingIdx] = spec;
            else if (!schemaHas) pending.push(spec);
            else {
                // Redefining a saved schema field: stage the new spec
                // so SAVE FIELD SET persists the change.
                pending.push(spec);
            }
            $('#attribute-new-name').val(''); $('#attribute-new-value').val('');
            core.saveAnnotations(); refreshPanelAfterEdit(core, target); core.render();
        });

        $('#attribute-save-schema').off('click').on('click', function () {
            const core = getCore(); const target = resolvePanelObject(obj);
            if (!target) return;
            const label = target.label;
            const schemaToSave = getSchema(label).slice();
            Object.keys(target.attributes || {}).forEach(name => {
                if (RESERVED_ATTR_NAMES.includes(name)) return;
                if (!schemaToSave.some(s => s.name === name)) {
                    const type = inferType(target.attributes[name]);
                    schemaToSave.push({
                        name: name, label: name,
                        input_type: type,
                        // This object's value is not the class default.
                        default_value: type === 'checkbox' ? false
                            : (type === 'number' ? 0 : ''),
                        values: [], mutable: true
                    });
                }
            });
            const videoUuid = (window.Z2YY_VIDEO_UUID || '');
            $.ajax({
                url: '/api/classes/attributes', type: 'POST', contentType: 'application/json',
                data: JSON.stringify({ label_name: label, schema: schemaToSave, video_uuid: videoUuid }),
                success: function (res) {
                    if (!res || !res.success) { if (window.sysAlert) sysAlert('Failed to save attribute schema: ' + ((res && res.message) || ''), 'error'); return; }
                    window.attributeSchemas[label] = res.schema || schemaToSave;
                    window._pendingSchemaFields[label] = [];
                    if (typeof window.showToast === 'function') window.showToast('Attribute schema saved for class [' + label + ']', 2000);
                    // The frame/selection may have moved while the request
                    // was in flight: only re-render if the panel object is
                    // still in the current frame and still selected, and
                    // render the resolved current-frame object, not the
                    // stale captured one.
                    const currentCore = getCore();
                    const current = resolvePanelObject(target);
                    if (current && currentCore && currentCore.selectedObjectId === current.id) {
                        window.renderAttributePanel(current);
                    }
                },
                error: function () { if (typeof window.showToast === 'function') window.showToast('Failed to save attribute schema.', 2500); }
            });
        });

        delBtn.off('click').on('click', async function () {
            if (!guardPanelEdit('delete objects')) return;
            if (!(await window.z2yConfirm('Delete this object? (Ctrl+Z to undo)'))) return;
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target || !guardPanelEdit('delete objects')) return;
            const idx = core.annotations.objects.findIndex(o => o.id === target.id);
            if (idx >= 0) core.annotations.objects.splice(idx, 1);
            if (core.selectedObjectId === target.id) core.selectedObjectId = null;
            core.saveAnnotations(); core.updateSidebarList(); core.render();
            if (window.showToast) showToast('Object deleted (Ctrl+Z to undo)', 2500);
        });
        restoreFocus();
    };

    $(document).on('dblclick', '#segmentation-object-list > div', function () {
        const core = getCore();
        if (core && core.getSelectedObject && core.getSelectedObject()) {
            const obj = core.getSelectedObject();
            if (obj && obj.type === 'points' && typeof window.showToast === 'function') {
                window.showToast('POINTS object count: ' + (obj.points || []).length, 1600);
            }
        }
    });
})();
