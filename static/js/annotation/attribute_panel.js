// AttributePanel — CVAT-style per-object attributes (occluded, OCR text, custom) + z-order
(function () {
    window.attributeSchemas = window.attributeSchemas || {};
    window.defaultAttributeSchema = window.defaultAttributeSchema || [
        { name: 'ocr_text', label: 'OCR Text', input_type: 'text', default_value: '', values: [], mutable: true }
    ];
    window._pendingSchemaFields = window._pendingSchemaFields || {};

    function getCore() { return window.annotationCore || null; }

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
            if (!base.some(x => x.name === p.name)) base.push(p);
        });
        return base;
    }

    function inferType(value) {
        if (typeof value === 'boolean') return 'checkbox';
        if (typeof value === 'number') return 'number';
        return 'text';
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

    function addFieldRow(container, panelObj, label, name, type, value, options, onRemove) {
        const group = $('<div class="form-group mb-2"></div>');
        const header = $('<div class="d-flex justify-content-between align-items-center mb-1"></div>');
        const lab = $('<label class="small font-weight-bold text-muted font-monospace mb-0"></label>')
            .text((label || name) + '  [' + (name || '') + ']');
        header.append(lab);
        const remove = $('<button type="button" class="btn btn-xs btn-link text-danger p-0" title="Remove field">&times;</button>');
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
        input.on('change', function () {
            const core = getCore();
            const obj = resolvePanelObject(panelObj);
            if (!obj) return;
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
        const empty = $('#attribute-panel-empty');
        const body = $('#attribute-panel-body');
        const delBtn = $('#attribute-delete-object');
        if (!obj) {
            empty.show(); body.hide(); delBtn.prop('disabled', true);
            return;
        }
        empty.hide(); body.show(); delBtn.prop('disabled', false);
        $('#attribute-object-title').text((obj.label || 'object') + ' · ' + String(obj.id || '').slice(0, 18));
        $('#attribute-object-type').text((obj.type || 'bbox').toUpperCase());

        const occluded = $('#attribute-occluded');
        occluded.off('change').prop('checked', !!obj.occluded);
        occluded.on('change', function () {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            target.occluded = this.checked;
            core.saveAnnotations(); core.updateSidebarList(); window.renderAttributePanel(target); core.render();
        });

        const zInput = $('#attribute-zorder');
        zInput.off('change').val(obj.z_order === undefined || obj.z_order === null ? 0 : obj.z_order);
        zInput.on('change', function () {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            const value = parseInt(this.value);
            target.z_order = Number.isFinite(value) ? value : 0;
            core.saveAnnotations(); core.updateSidebarList(); window.renderAttributePanel(target); core.render();
        });

        const reorderPanelObject = (action) => {
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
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
            const value = Object.prototype.hasOwnProperty.call(current, name)
                ? current[name] : spec.default_value;
            addFieldRow(fields, obj, spec.label || name, name, spec.input_type || 'text', value,
                spec.values || [], function () {
                    const core = getCore(); const target = resolvePanelObject(obj);
                    if (!target) return;
                    target.attributes = target.attributes || {};
                    delete target.attributes[name];
                    const list = window._pendingSchemaFields[target.label] || [];
                    window._pendingSchemaFields[target.label] = list.filter(p => p.name !== name);
                    core.saveAnnotations(); core.updateSidebarList(); window.renderAttributePanel(target); core.render();
                });
        });
        // Preserve attributes that came from importers but are not in the schema yet.
        Object.keys(current).forEach(name => {
            if (schemaNames.has(name)) return;
            addFieldRow(fields, obj, name, name, inferType(current[name]), current[name], [], function () {
                const core = getCore(); const target = resolvePanelObject(obj);
                if (!target) return;
                target.attributes = target.attributes || {};
                delete target.attributes[name];
                core.saveAnnotations(); core.updateSidebarList(); window.renderAttributePanel(target); core.render();
            });
        });
        if (!fields.children().length) {
            fields.append($('<div class="small text-muted font-monospace mb-2"></div>')
                .text('No custom fields for this class yet. Use ADD below.'));
        }

        $('#attribute-add-field').off('click').on('click', function () {
            const core = getCore(); const target = resolvePanelObject(obj);
            if (!target) return;
            const name = ($('#attribute-new-name').val() || '').trim();
            const type = $('#attribute-new-type').val() || 'text';
            let raw = $('#attribute-new-value').val() || '';
            if (!name) { if (typeof window.showToast === 'function') window.showToast('Enter an attribute name first.', 1800); return; }
            const values = type === 'select' || type === 'radio' ? String(raw).split(',').map(v => v.trim()).filter(Boolean) : [];
            const defaultValue = type === 'checkbox' ? false : (type === 'number' ? (parseFloat(raw) || 0) : (values[0] || raw));
            target.attributes = target.attributes || {};
            target.attributes[name] = defaultValue;
            const pending = window._pendingSchemaFields[target.label] = window._pendingSchemaFields[target.label] || [];
            if (!pending.some(p => p.name === name)) {
                pending.push({ name: name, label: name, input_type: type, default_value: defaultValue, values: values, mutable: true });
            }
            $('#attribute-new-name').val(''); $('#attribute-new-value').val('');
            core.saveAnnotations(); core.updateSidebarList(); window.renderAttributePanel(target); core.render();
        });

        $('#attribute-save-schema').off('click').on('click', function () {
            const core = getCore(); const target = resolvePanelObject(obj);
            if (!target) return;
            const label = target.label;
            const schemaToSave = getSchema(label).slice();
            Object.keys(target.attributes || {}).forEach(name => {
                if (!schemaToSave.some(s => s.name === name)) {
                    schemaToSave.push({
                        name: name, label: name,
                        input_type: inferType(target.attributes[name]),
                        default_value: target.attributes[name],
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
                    if (res && res.success) {
                        window.attributeSchemas[label] = res.schema || schemaToSave;
                        window._pendingSchemaFields[label] = [];
                        if (typeof window.showToast === 'function') window.showToast('Attribute schema saved for class [' + label + ']', 2000);
                        window.renderAttributePanel(target);
                    }
                },
                error: function () { if (typeof window.showToast === 'function') window.showToast('Failed to save attribute schema.', 2500); }
            });
        });

        delBtn.off('click').on('click', async function () {
            if (!(await window.z2yConfirm('Delete this object? (Ctrl+Z to undo)'))) return;
            const core = getCore(); if (!core) return;
            const target = resolvePanelObject(obj);
            if (!target) return;
            const idx = core.annotations.objects.findIndex(o => o.id === target.id);
            if (idx >= 0) core.annotations.objects.splice(idx, 1);
            if (core.selectedObjectId === target.id) core.selectedObjectId = null;
            core.saveAnnotations(); core.updateSidebarList(); core.render();
            if (window.showToast) showToast('Object deleted (Ctrl+Z to undo)', 2500);
        });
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
