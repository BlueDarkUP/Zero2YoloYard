// PoseAnnotator
class PoseAnnotator {
    constructor(core, options = {}) {
        this.core = core;
        this.embedded = Boolean(options.embedded);
        this.isActiveFn = typeof options.isActive === 'function' ? options.isActive : null;
        this.onObjectsChanged = typeof options.onObjectsChanged === 'function' ? options.onObjectsChanged : null;

        this.selectedKeypointIndex = null;
        this.hoveredKeypoint = null; // { objId, index }
        this.draggedKeypointIndex = null;
        this.isDraggingPoint = false;
        this.draggedPointSnapshot = null; // { objId, index, x, y }
        this.draggedPointStartPt = null;
        this.draggedPointMoved = false;

        this.isPlacingNewInstance = false;
        this.armedClass = null;

        this.isFreeformAdding = false;
        this.activeNewInstance = null;
        this.isAppendingToExisting = false;

        this.isGkdtModeActive = false;

        this.hoverPoint = null;

        this.nameInputEl = null;

        this.initDOM();
        this.bindShortcuts();
        this.updateSidebarList();
    }

    isPoseActive() {
        return this.isActiveFn ? Boolean(this.isActiveFn()) : true;
    }

    notifyObjectsChanged() {
        if (this.onObjectsChanged) this.onObjectsChanged();
    }

    // Same degenerate rule as the shared prediction validation in
    // labelVideo / prediction_validation.py: at least one keypoint
    // with v > 0 and finite, non-boolean, non-empty coordinates.
    isValidPosePrediction(obj) {
        if (typeof window !== 'undefined' &&
            typeof window.__z2yIsValidPosePrediction === 'function') {
            return window.__z2yIsValidPosePrediction(obj);
        }
        const finite = (v) => v !== null && v !== undefined &&
            typeof v !== 'boolean' &&
            !(typeof v === 'string' && v.trim() === '') &&
            Number.isFinite(Number(v));
        return Boolean(obj && Array.isArray(obj.keypoints) &&
            obj.keypoints.some(kp => kp && (kp.v ?? 2) > 0 &&
                finite(kp.x) && finite(kp.y)));
    }

    schemaStorageKey(label) {
        return `zyy_pose_schema_global::${label}`;
    }

    getDefaultCOCO17Schema() {
        return {
            points: [
                "nose", "left_eye", "right_eye", "left_ear", "right_ear",
                "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                "left_wrist", "right_wrist", "left_hip", "right_hip",
                "left_knee", "right_knee", "left_ankle", "right_ankle"
            ],
            edges: [
                ["right_ankle", "right_knee"], ["right_knee", "right_hip"], ["left_ankle", "left_knee"],
                ["left_knee", "left_hip"], ["right_hip", "left_hip"], ["right_shoulder", "right_hip"],
                ["left_shoulder", "left_hip"], ["right_shoulder", "left_shoulder"], ["right_shoulder", "right_elbow"],
                ["left_shoulder", "left_elbow"], ["right_elbow", "right_wrist"], ["left_elbow", "left_wrist"],
                ["right_eye", "left_eye"], ["nose", "right_eye"], ["nose", "left_eye"],
                ["right_eye", "right_ear"], ["left_eye", "left_ear"]
            ]
        };
    }

    getSchema(label) {
        if (!label) label = 'person';

        if (window.classKeypointSchemas && window.classKeypointSchemas[label]) {
            const s = typeof window.classKeypointSchemas[label] === 'string'
                ? JSON.parse(window.classKeypointSchemas[label])
                : window.classKeypointSchemas[label];
            if (s) {
                const pts = Array.isArray(s.points) && s.points.length > 0 ? s.points : (Array.isArray(s.keypoints) ? s.keypoints : []);
                const edg = Array.isArray(s.edges) && s.edges.length > 0 ? s.edges : (Array.isArray(s.skeleton) ? s.skeleton : []);
                if (pts && pts.length > 0) {
                    return { points: pts, edges: edg };
                }
            }
        }

        try {
            const raw = localStorage.getItem(this.schemaStorageKey(label)) ||
                        localStorage.getItem(`zyy_pose_schema::${this.core.videoUuid}::${label}`);
            if (raw) {
                const parsed = JSON.parse(raw);
                if (parsed) {
                    const pts = Array.isArray(parsed.points) && parsed.points.length > 0 ? parsed.points : (Array.isArray(parsed.keypoints) ? parsed.keypoints : []);
                    const edg = Array.isArray(parsed.edges) && parsed.edges.length > 0 ? parsed.edges : (Array.isArray(parsed.skeleton) ? parsed.skeleton : []);
                    if (pts && pts.length > 0) {
                        return { points: pts, edges: edg };
                    }
                }
            }
        } catch (e) { /* ignore */ }

        return this.getDefaultCOCO17Schema();
    }

    saveSchema(label, schema) {
        if (!label) return;
        const schemaData = {
            points: schema.points || [],
            edges: schema.edges || []
        };

        if (!window.classKeypointSchemas) window.classKeypointSchemas = {};
        window.classKeypointSchemas[label] = schemaData;

        try {
            localStorage.setItem(this.schemaStorageKey(label), JSON.stringify(schemaData));
            localStorage.setItem(`zyy_pose_schema::${this.core.videoUuid}::${label}`, JSON.stringify(schemaData));
        } catch (e) { /* ignore */ }

        $.ajax({
            url: '/api/saveClassKeypointSchema',
            type: 'POST',
            contentType: 'application/json',
            data: JSON.stringify({ label: label, schema: schemaData, video_uuid: this.core.videoUuid }),
            success: function(res) {
                if (!res.success) {
                    console.warn("Failed to persist keypoint schema:", res.message); if (window.sysAlert) sysAlert("Failed to save keypoint schema: " + (res.message||""), "error");
                }
            },
            error: function(xhr, status, err) {
                console.warn("Failed to persist keypoint schema:", err); if (window.sysAlert) sysAlert("Failed to save keypoint schema. Please retry.", "error");
            }
        });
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

    getColorForClass(label) {
        if (this.core && typeof this.core.classColorFor === 'function') return this.core.classColorFor(label);
        if (typeof window.stringToColor === 'function') return window.stringToColor(label);
        return '#38BDF8';
    }

    initDOM() {
        const self = this;

        $(document).off('click', '#btn-show-gkdt-panel').on('click', '#btn-show-gkdt-panel', function () {
            $('#btn-show-gkdt-panel').removeClass('btn-outline-secondary').addClass('btn-outline-danger active');
            $('#btn-show-truelam-panel').removeClass('btn-outline-warning active').addClass('btn-outline-secondary');
            $('#btn-show-interp-panel').removeClass('btn-outline-info active').addClass('btn-outline-secondary');
            $('#gkdt-panel-controls').show();
            $('#truelam-panel-controls, #interp-panel-controls').hide();
        });

        $(document).off('click', '#btn-show-truelam-panel').on('click', '#btn-show-truelam-panel', function () {
            $('#btn-show-truelam-panel').removeClass('btn-outline-secondary').addClass('btn-outline-warning active');
            $('#btn-show-gkdt-panel').removeClass('btn-outline-danger active').addClass('btn-outline-secondary');
            $('#btn-show-interp-panel').removeClass('btn-outline-info active').addClass('btn-outline-secondary');
            $('#truelam-panel-controls').show();
            $('#gkdt-panel-controls, #interp-panel-controls').hide();
        });

        $(document).off('click', '#btn-show-interp-panel').on('click', '#btn-show-interp-panel', function () {
            $('#btn-show-interp-panel').removeClass('btn-outline-secondary').addClass('btn-outline-info active');
            $('#btn-show-gkdt-panel').removeClass('btn-outline-danger active').addClass('btn-outline-secondary');
            $('#btn-show-truelam-panel').removeClass('btn-outline-warning active').addClass('btn-outline-secondary');
            $('#interp-panel-controls').show();
            $('#gkdt-panel-controls, #truelam-panel-controls').hide();
        });

        $(document).off('click', '#btn-toggle-gkdt-interactive').on('click', '#btn-toggle-gkdt-interactive', function () {
            self.isGkdtModeActive = !self.isGkdtModeActive;
            const $btn = $(this);

            if (self.isGkdtModeActive) {
                $btn.removeClass('btn-outline-danger').addClass('btn-danger text-white')
                    .html('<i class="bi bi-crosshair mr-1"></i>GKDT Point-Click ON (Click Target)');
                self.core.canvas.style.cursor = 'crosshair';
                if (typeof window.showToast === 'function') {
                    window.showToast('🎯 GKDT Point-Click Active: Click any target object in image, SAM 2.1 + GKDT will extract its pose!', 3500);
                }
            } else {
                $btn.removeClass('btn-danger text-white').addClass('btn-outline-danger')
                    .html('<i class="bi bi-crosshair mr-1"></i>Enable Point-Click');
                self.core.canvas.style.cursor = 'default';
                if (typeof window.showToast === 'function') {
                    window.showToast('⏸️ Switched to manual pose annotation mode', 2000);
                }
            }
        });

        $(document).off('click', '#btn-truelam-pose-batch').on('click', '#btn-truelam-pose-batch', function (e) {
            if (e) { e.preventDefault(); e.stopPropagation(); }

            let cls = self.getSelectedClass();
            const customPrompt = $('#pose-truelam-prompt-input').val().trim();

            if (!cls) {
                if (customPrompt) {
                    cls = customPrompt;
                } else {
                    const firstClassLi = $('#class-list li').first();
                    if (firstClassLi.length && firstClassLi.data('class-name')) {
                        cls = firstClassLi.data('class-name');
                    }
                }
            }

            if (!cls) {
                const warnMsg = '⚠️ Please select a class or enter target text (e.g. person, dog)';
                if (typeof window.showToast === 'function') {
                    window.showToast(warnMsg, 3500);
                } else {
                    window.sysAlert(warnMsg, "warning");
                }
                return;
            }

            const promptToUse = customPrompt || cls;
            const $btn = $(this);
            $btn.prop('disabled', true).html('<span class="spinner-border spinner-border-sm mr-1"></span> SAM3 + GKDT Detecting...');

            if (typeof window.showToast === 'function') {
                window.showToast(`🔍 Running SAM3 open-vocabulary detection [${promptToUse}] -> [${cls}] pose generation...`, 4000);
            }

            const currentFrame = (typeof self.core.currentFrame !== 'undefined') ? self.core.currentFrame : parseInt($('#frame-slider').val() || '0', 10);
            const requestFrame = currentFrame;
            const videoUuid = self.core.videoUuid || (window.annotationCore ? window.annotationCore.videoUuid : '');

            $.ajax({
                url: '/api/gkdt_sam3_batch_pose_predict',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({
                    video_uuid: videoUuid,
                    frame_number: currentFrame,
                    class_label: cls,
                    text_prompt: promptToUse,
                    confidence: 0.25
                }),
                success: function(res) {
                    $btn.prop('disabled', false).html('<i class="bi bi-magic mr-1"></i>Detect Current Frame');
                    if (self.core.currentFrame !== requestFrame) {
                        if (typeof window.showToast === 'function') {
                            window.showToast('Pose result discarded: the frame changed while it was running.', 3000);
                        }
                        return;
                    }
                    const poseObjects = Array.isArray(res.pose_objects)
                        ? res.pose_objects : [];
                    const validPoseObjects = poseObjects.filter(obj =>
                        self.isValidPosePrediction(obj));
                    // Local rejects plus upstream degenerate skips the
                    // server already removed from pose_objects.
                    const skippedPose = poseObjects.length - validPoseObjects.length
                        + Math.max(0, Number(res.skipped_degenerate) || 0);
                    if (res.success && validPoseObjects.length > 0) {
                        if (typeof window.showToast === 'function') {
                            window.showToast(`🎉 Successfully detected & attached ${validPoseObjects.length} pose skeletons for '${promptToUse}'!`
                                + (skippedPose ? ` Skipped ${skippedPose} degenerate prediction(s).` : ''), 3500);
                        }

                        if (!self.core.annotations) self.core.annotations = { objects: [] };
                        if (!self.core.annotations.objects) self.core.annotations.objects = [];

                        validPoseObjects.forEach(obj => {
                            self.core.annotations.objects.push(obj);
                        });

                        if (typeof self.core.saveAnnotations === 'function') {
                            self.core.saveAnnotations();
                        }
                        if (typeof self.updateSidebarList === 'function') {
                            self.updateSidebarList();
                        }
                        self.notifyObjectsChanged();
                        if (typeof self.core.render === 'function') {
                            self.core.render();
                        }
                    } else {
                        const warnMsg = skippedPose
                            ? `⚠️ Skipped ${skippedPose} degenerate pose prediction(s); no valid pose for '${promptToUse}'`
                            : `⚠️ SAM3 could not detect targets matching '${promptToUse}' in current frame`;
                        if (typeof window.showToast === 'function') {
                            window.showToast(warnMsg, 3500);
                        } else {
                            window.sysAlert(warnMsg, "warning");
                        }
                    }
                },
                error: function(err) {
                    $btn.prop('disabled', false).html('<i class="bi bi-magic mr-1"></i>Detect Current Frame');
                    const msg = (err.responseJSON && err.responseJSON.message) ? err.responseJSON.message : 'Pose detection service error';
                    if (typeof window.showToast === 'function') {
                        window.showToast('⚠️ ' + msg, 3500);
                    } else {
                        window.sysAlert(msg, 'warning');
                    }
                }
            });
        });

        $(document).off('click', '#btn-truelam-pose-dataset-batch').on('click', '#btn-truelam-pose-dataset-batch', async function (e) {
            if (e) { e.preventDefault(); e.stopPropagation(); }

            let cls = self.getSelectedClass();
            const customPrompt = $('#pose-truelam-prompt-input').val().trim();

            if (!cls) {
                if (customPrompt) {
                    cls = customPrompt;
                } else {
                    const firstClassLi = $('#class-list li').first();
                    if (firstClassLi.length && firstClassLi.data('class-name')) {
                        cls = firstClassLi.data('class-name');
                    }
                }
            }

            if (!cls) {
                const warnMsg = '⚠️ Please select a class or enter target text (e.g. person, dog)';
                if (typeof window.showToast === 'function') window.showToast(warnMsg, 3500);
                else window.sysAlert(warnMsg, "warning");
                return;
            }

            const promptToUse = customPrompt || cls;
            if (!(await window.z2yConfirm(`🚀 Start SAM3 + GKDT Pose Auto-Labeling for full dataset?\n\nTarget Class: [${cls}]\nSearch Prompt: [${promptToUse}]\n\nPose skeletons will be automatically generated for all video frames in the background.`))) {
                return;
            }

            const $btn = $(this);
            $btn.prop('disabled', true).html('<span class="spinner-border spinner-border-sm mr-1"></span> Processing Dataset...');

            let videoUuids = [self.core.videoUuid || (window.annotationCore ? window.annotationCore.videoUuid : '')];
            if (window.datasetVideoUuids && Array.isArray(window.datasetVideoUuids) && window.datasetVideoUuids.length > 0) {
                videoUuids = window.datasetVideoUuids;
            }

            $.ajax({
                url: '/api/apply_pose_class_to_videos',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({
                    video_uuids: videoUuids,
                    class_name: cls,
                    confidence_threshold: 0.25,
                    process_all_frames: true
                }),
                success: function(res) {
                    $btn.prop('disabled', false).html('<i class="bi bi-collection-play mr-1"></i>Apply to Dataset');
                    if (res.success && res.task_uuid) {
                        if (typeof window.showToast === 'function') {
                            window.showToast(`🚀 Dataset pose auto-labeling task started in background! (Class: ${cls})`, 4000);
                        } else {
                            window.sysAlert("Dataset pose auto-labeling task started in background.", "success");
                        }
                    } else {
                        const warnMsg = '⚠️ Failed to start dataset task: ' + (res.message || 'Unknown error');
                        if (typeof window.showToast === 'function') window.showToast(warnMsg, 3500);
                        else window.sysAlert(warnMsg, "warning");
                    }
                },
                error: function(err) {
                    $btn.prop('disabled', false).html('<i class="bi bi-collection-play mr-1"></i>Apply to Dataset');
                    const msg = (err.responseJSON && err.responseJSON.message) ? err.responseJSON.message : 'Task launch failed';
                    if (typeof window.showToast === 'function') window.showToast('⚠️ ' + msg, 3500);
                    else window.sysAlert(msg, 'warning');
                }
            });
        });

        $(document).off('click', '#btn-set-pose-interp-start').on('click', '#btn-set-pose-interp-start', function () {
            const currFrame = self.core.currentFrame;
            $('#pose-interp-start-frame').val(currFrame);
            if (typeof window.showToast === 'function') {
                window.showToast(`📍 Set frame #${currFrame} as interpolation start frame`, 2000);
            }
        });

        $(document).off('click', '#btn-set-pose-interp-end').on('click', '#btn-set-pose-interp-end', function () {
            const currFrame = self.core.currentFrame;
            $('#pose-interp-end-frame').val(currFrame);
            if (typeof window.showToast === 'function') {
                window.showToast(`📍 Set frame #${currFrame} as interpolation end frame`, 2000);
            }
        });

        $(document).off('click', '#btn-exec-pose-interpolate').on('click', '#btn-exec-pose-interpolate', async function () {
            const startFrame = parseInt($('#pose-interp-start-frame').val(), 10);
            const endFrame = parseInt($('#pose-interp-end-frame').val(), 10);
            const warn = (msg) => {
                if (typeof window.showToast === 'function') window.showToast(msg, 3500);
                else window.sysAlert(msg, "warning");
            };

            if (!Number.isInteger(startFrame) || !Number.isInteger(endFrame)) {
                warn('⚠️ Please specify both Start Frame and End Frame for interpolation!');
                return;
            }
            if (startFrame >= endFrame) {
                warn('⚠️ End frame must be greater than start frame!');
                return;
            }
            const slider = document.getElementById('frame-slider');
            const minFrame = slider ? parseInt(slider.min, 10) : NaN;
            const maxFrame = slider ? parseInt(slider.max, 10) : NaN;
            if (Number.isInteger(minFrame) && Number.isInteger(maxFrame) &&
                (startFrame < minFrame || endFrame > maxFrame)) {
                warn(`⚠️ Interpolation range #${startFrame} -> #${endFrame} is outside this task's frames #${minFrame} - #${maxFrame}.`);
                return;
            }
            if (endFrame - startFrame < 2) {
                warn('⚠️ Start and end frames are adjacent; there is no intermediate frame to interpolate.');
                return;
            }
            if (self.core.guardFrameReady &&
                !self.core.guardFrameReady('interpolate keypoints')) return;
            const selectedForInterp = self.core.selectedObjectId;
            if (!(await window.z2yConfirm(
                    `Interpolate keypoints on frames #${startFrame} -> #${endFrame}? ` +
                    `Intermediate frames #${startFrame + 1} - #${endFrame - 1} will be overwritten` +
                    (selectedForInterp ? ' for the selected skeleton.' : ' for every skeleton present at both ends.')))) {
                return;
            }
            if (typeof self.core.flushSaves === 'function') {
                const flushed = await self.core.flushSaves();
                if (flushed && !flushed.success) {
                    warn('⚠️ Interpolation aborted: pending saves failed or conflicted; resolve them first.');
                    return;
                }
            }

            const selectedObjId = self.core.selectedObjectId;
            const $btn = $(this);
            $btn.prop('disabled', true).html('<i class="spinner-border spinner-border-sm mr-1"></i>Interpolating...');

            $.ajax({
                url: '/api/frames/versions',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({
                    video_uuid: self.core.videoUuid,
                    start_frame: Math.min(startFrame, endFrame),
                    end_frame: Math.max(startFrame, endFrame)
                }),
                success: function (verRes) {
                    $.ajax({
                        url: '/api/interpolatePoseKeypoints',
                        type: 'POST',
                        contentType: 'application/json',
                        data: JSON.stringify({
                            video_uuid: self.core.videoUuid,
                            object_id: selectedObjId || null,
                            start_frame_number: startFrame,
                            end_frame_number: endFrame,
                            expected_versions: (verRes && verRes.versions) || {}
                        }),
                        success: function (res) {
                            $btn.prop('disabled', false).html('<i class="bi bi-arrow-down-up mr-1"></i>Execute Interpolation');
                            if (res.success) {
                                if (res.warnings && res.warnings.length) {
                                    if (typeof window.sysWarnings === 'function') {
                                        window.sysWarnings(res.message || 'Interpolation warnings', res.warnings);
                                    } else {
                                        window.sysAlert(res.message + ' Warnings: ' + res.warnings.join(' '), 'warning');
                                    }
                                } else if (typeof window.showToast === 'function') {
                                    window.showToast(`✨ ${res.message}`, 4000);
                                } else {
                                    window.sysAlert(res.message, "success");
                                }
                                self.core.fetchAnnotations();
                            } else {
                                const err = res.message || 'Keypoint interpolation failed';
                                if (typeof window.showToast === 'function') window.showToast(`❌ ${err}`, 3500);
                                else window.sysAlert(err, "error");
                            }
                        },
                        error: function (xhr) {
                            $btn.prop('disabled', false).html('<i class="bi bi-arrow-down-up mr-1"></i>Execute Interpolation');
                            const err = xhr.responseJSON?.message || 'Server timeout';
                            if (typeof window.showToast === 'function') window.showToast(`❌ ${err}`, 3500);
                            else window.sysAlert(err, "error");
                        }
                    });
                },
                error: function () {
                    $btn.prop('disabled', false).html('<i class="bi bi-arrow-down-up mr-1"></i>Execute Interpolation');
                    if (typeof window.showToast === 'function') window.showToast('❌ Failed to fetch frame versions', 3500);
                }
            });
        });

        $(document).off('click', '#btn-add-skeleton').on('click', '#btn-add-skeleton', function () {
            const cls = self.getSelectedClass();
            if (!cls) {
                if (typeof window.showToast === 'function') {
                    window.showToast('⚠️ Please select/create a category in the right Class Registry first', 3000);
                }
                return;
            }
            self.isPlacingNewInstance = true;
            self.armedClass = cls;
            self.isFreeformAdding = false;
            if (self.core.canvas) self.core.canvas.style.cursor = 'crosshair';
            if (typeof window.showToast === 'function') {
                window.showToast(`🎯 Click anywhere on canvas to place [${cls}] skeleton`, 2500);
            }
        });

        $(document).off('click', '#btn-add-keypoint-selected').on('click', '#btn-add-keypoint-selected', function () {
            self.armAppendKeypoint();
        });

        $(document).off('click', '#btn-edit-pose-schema').on('click', '#btn-edit-pose-schema', function () {
            const cls = self.getSelectedClass();
            if (!cls) {
                if (typeof window.showToast === 'function') {
                    window.showToast('⚠️ Please select/create a category in the right Class Registry first', 3000);
                }
                return;
            }
            self.openSchemaEditor(cls);
        });

        $(document).off('click', '#btn-finish-pose-freeform').on('click', '#btn-finish-pose-freeform', function () {
            self.finishFreeformAdding();
        });

        $(document).off('click', '.task-pose [data-v]').on('click', '.task-pose [data-v]', function () {
            const v = parseInt($(this).data('v'));
            self.setSelectedKeypointVisibility(v);
        });

        this.updateVisibilityButtonsUI();
    }

    bindShortcuts() {
        const self = this;
        window.addEventListener('keydown', (e) => {
            if (!self.isPoseActive()) return;
            if (e.isComposing || e.keyCode === 229 || $(e.target).is('input, textarea, select, [contenteditable="true"]')) return;
            if ($('.modal.show').length || $('#keybind-modal').is(':visible') || $('#pose-schema-modal').length) return;
            if (window.isSamModeActive || window.isLamModeActive || window.isTrueLamModeActive) return;

            if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (self.isDraggingPoint) {
                    // Cancel the drag: cancelCurrent rolls the point back
                    // to its drag-start position.
                    self.cancelCurrent();
                    return;
                }
                if (self.nameInputEl) { self.cancelNameInput(); return; }
                if (self.isPlacingNewInstance) {
                    self.isPlacingNewInstance = false;
                    self.armedClass = null;
                    if (typeof window.showToast === 'function') window.showToast('Placement cancelled', 1200);
                    return;
                }
                if (self.isFreeformAdding) {
                    self.finishFreeformAdding();
                    return;
                }
                if (self.selectedKeypointIndex !== null) {
                    self.selectedKeypointIndex = null;
                    self.updateVisibilityButtonsUI();
                    self.updateSidebarList();
                    self.notifyObjectsChanged();
                    self.core.render();
                    return;
                }
                if (self.core.selectedObjectId) {
                    self.core.selectedObjectId = null;
                    self.updateSidebarList();
                    self.notifyObjectsChanged();
                    self.core.render();
                }
                return;
            }

            if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (self.nameInputEl) { self.confirmNameInput(); return; }
                if (self.isFreeformAdding) { self.finishFreeformAdding(); return; }
            }

            if ((e.key === 'Delete' || e.key === 'Backspace') && !e.ctrlKey && !e.metaKey && !e.altKey) {
                self.deleteSelection();
                return;
            }

            if (['0', '1', '2'].includes(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey &&
                self.selectedKeypointIndex !== null && self.getSelectedObject()) { e.stopPropagation();
                e.preventDefault();
                self.setSelectedKeypointVisibility(parseInt(e.key));
            }
        });
    }

    showNameInput(screenX, screenY, defaultName) {
        this.cancelNameInput();
        const input = document.createElement('input');
        input.type = 'text';
        input.value = defaultName || '';
        input.placeholder = 'Keypoint name, e.g. nose / joint_1 ...';
        input.className = 'pose-inline-name-input';
        input.style.left = `${screenX}px`;
        input.style.top = `${screenY}px`;
        document.body.appendChild(input);
        input.focus();
        input.select();

        const self = this;
        input.addEventListener('keydown', (e) => {
            e.stopPropagation();
            if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); self.confirmNameInput(); }
            else if (e.key === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); self.cancelNameInput(); }
        });
        input.addEventListener('blur', () => { self.confirmNameInput(); });

        this.nameInputEl = input;
    }

    confirmNameInput() {
        if (!this.nameInputEl) return;
        const el = this.nameInputEl;
        this.nameInputEl = null;
        const val = el.value.trim();
        const obj = this.activeNewInstance;
        if (obj && obj.keypoints.length > 0) {
            const lastPt = obj.keypoints[obj.keypoints.length - 1];
            lastPt.name = val || `point_${obj.keypoints.length}`;
        }
        el.remove();
        this.recomputeBbox(obj);
        this.core.saveAnnotations();
        this.updateSidebarList();
        this.notifyObjectsChanged();
        this.core.render();
    }

    cancelNameInput() {
        if (!this.nameInputEl) return;
        const el = this.nameInputEl;
        this.nameInputEl = null;
        const obj = this.activeNewInstance;
        if (obj && obj.keypoints.length > 0) {
            const deletedIndex = obj.keypoints.length - 1;
            obj.keypoints.pop();
            this.adjustIndicesAfterKeypointDelete(obj.id, deletedIndex);
        }
        el.remove();
        this.recomputeBbox(obj);
        this.updateSidebarList();
        this.notifyObjectsChanged();
        this.core.render();
    }

    // Add keypoints to the already-selected skeleton (freeform flow
    // reused, but finishing/cancelling must not delete the existing
    // object the way an empty new instance is cleaned up).
    armAppendKeypoint() {
        const obj = this.getSelectedObject();
        if (!obj || obj.type !== 'keypoint') {
            if (typeof window.showToast === 'function') {
                window.showToast('Select a skeleton first, then add keypoints to it.', 2600);
            }
            return false;
        }
        if (!Array.isArray(obj.keypoints)) obj.keypoints = [];
        this.isFreeformAdding = true;
        this.isAppendingToExisting = true;
        this.activeNewInstance = obj;
        this.isPlacingNewInstance = false;
        this.armedClass = null;
        $('#btn-finish-pose-freeform').show();
        if (this.core.canvas) this.core.canvas.style.cursor = 'crosshair';
        if (typeof window.showToast === 'function') {
            window.showToast('Click canvas to add keypoints to the selected skeleton; Enter / right-click to finish', 3200);
        }
        this.core.render();
        return true;
    }

    finishFreeformAdding() {
        if (this.nameInputEl) this.confirmNameInput();
        const obj = this.activeNewInstance;
        const wasAppending = this.isAppendingToExisting;
        if (obj && obj.keypoints.length === 0 && !wasAppending) {
            const idx = this.core.annotations.objects.findIndex(o => o.id === obj.id);
            if (idx >= 0) this.core.annotations.objects.splice(idx, 1);
            this.core.selectedObjectId = null;
        }
        if (obj) this.recomputeBbox(obj);
        this.isFreeformAdding = false;
        this.isAppendingToExisting = false;
        this.activeNewInstance = null;
        $('#btn-finish-pose-freeform').hide();
        this.core.saveAnnotations();
        this.updateSidebarList();
        this.notifyObjectsChanged();
        this.core.render();
        if (typeof window.showToast === 'function') {
            window.showToast(wasAppending ? 'Keypoints added to skeleton' : '✅ Skeleton annotation complete', 1500);
        }
    }

    recomputeBbox(obj) {
        if (!obj || !obj.keypoints || obj.keypoints.length === 0) { if (obj) obj.bbox = null; return; }
        const visible = obj.keypoints.filter(k => (k.v ?? 2) > 0);
        const pts = visible.length > 0 ? visible : obj.keypoints;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        pts.forEach(p => {
            minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
            minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
        });
        const pad = 12;
        const imgW = (this.core.image && this.core.image.naturalWidth) || Infinity;
        const imgH = (this.core.image && this.core.image.naturalHeight) || Infinity;
        obj.bbox = [
            Math.max(0, minX - pad),
            Math.max(0, minY - pad),
            Math.min(imgW, maxX + pad),
            Math.min(imgH, maxY + pad)
        ];
    }

    setSelectedKeypointVisibility(v) {
        const obj = this.getSelectedObject();
        if (!obj || this.selectedKeypointIndex === null) return;
        const kp = obj.keypoints[this.selectedKeypointIndex];
        if (!kp) return;
        kp.v = v;
        this.core.saveAnnotations();
        this.updateVisibilityButtonsUI();
        this.updateSidebarList();
        this.notifyObjectsChanged();
        this.core.render();
    }

    getSelectedObject() {
        if (!this.core.selectedObjectId) return null;
        return (this.core.annotations.objects || []).find(o => o.id === this.core.selectedObjectId) || null;
    }

    // After deleting keypoint `deletedIndex` of object `objId`, keep the
    // selected/hovered/dragged indices pointing at the same keypoint.
    adjustIndicesAfterKeypointDelete(objId, deletedIndex) {
        const adjust = (index) => {
            if (index === null || index === undefined) return index;
            if (index === deletedIndex) return null;
            return index > deletedIndex ? index - 1 : index;
        };
        if (this.core.selectedObjectId === objId) {
            this.selectedKeypointIndex = adjust(this.selectedKeypointIndex);
            this.draggedKeypointIndex = adjust(this.draggedKeypointIndex);
        }
        if (this.hoveredKeypoint && this.hoveredKeypoint.objId === objId) {
            const next = adjust(this.hoveredKeypoint.index);
            this.hoveredKeypoint = (next === null) ? null : { objId, index: next };
        }
    }

    cancelCurrent() {
        // Unnamed in-progress point is popped (cancelNameInput semantics),
        // a dragged point rolls back to its drag-start position, GKDT
        // point-click mode turns off, and the cursor resets. Named points
        // already confirmed stay -- and the user is told so, instead of
        // wondering whether cancelling threw the skeleton away.
        let mutated = false;
        if (this.nameInputEl) { this.cancelNameInput(); mutated = true; }
        if (this.isDraggingPoint && this.draggedPointSnapshot) {
            const snap = this.draggedPointSnapshot;
            const obj = (this.core.annotations.objects || []).find(o => o.id === snap.objId);
            if (obj && obj.keypoints[snap.index]
                && (obj.keypoints[snap.index].x !== snap.x
                    || obj.keypoints[snap.index].y !== snap.y)) {
                obj.keypoints[snap.index].x = snap.x;
                obj.keypoints[snap.index].y = snap.y;
                this.recomputeBbox(obj);
                mutated = true;
            }
        }
        const active = this.activeNewInstance;
        // Appending to an existing skeleton: cancel must not delete it,
        // even if it currently has no keypoints.
        if (active && active.keypoints.length === 0
            && !this.isAppendingToExisting) {
            const idx = (this.core.annotations.objects || [])
                .findIndex(o => o.id === active.id);
            if (idx >= 0) {
                this.core.annotations.objects.splice(idx, 1);
                mutated = true;
            }
            if (this.core.selectedObjectId === active.id) {
                this.core.selectedObjectId = null;
            }
        } else if (active && active.keypoints.length > 0
            && typeof window.showToast === 'function') {
            window.showToast(
                `Freeform cancelled: ${active.keypoints.length} named keypoint(s) kept.`, 2500);
        }
        this.selectedKeypointIndex = null;
        this.hoveredKeypoint = null;
        this.draggedKeypointIndex = null;
        this.draggedPointSnapshot = null;
        this.draggedPointStartPt = null;
        this.draggedPointMoved = false;
        this.isDraggingPoint = false;
        this.isPlacingNewInstance = false;
        this.armedClass = null;
        this.isFreeformAdding = false;
        this.isAppendingToExisting = false;
        this.activeNewInstance = null;
        if (this.isGkdtModeActive) {
            this.isGkdtModeActive = false;
            $('#btn-toggle-gkdt-interactive')
                .removeClass('btn-danger text-white').addClass('btn-outline-danger')
                .html('<i class="bi bi-crosshair mr-1"></i>Enable Point-Click');
        }
        $('#btn-finish-pose-freeform').hide();
        if (this.core.canvas) this.core.canvas.style.cursor = 'default';
        // Persist the splice/rollback: without a save, an emptied pose
        // that was already on the server resurrects on the next fetch.
        // Only when the canvas still belongs to core.currentFrame --
        // loadFrame cancels before switching frames so this flush lands
        // on the frame the geometry came from; if some other path
        // already switched, saving would write it to the wrong frame.
        const canvasFrame = this.core ? this.core._canvasFrame : undefined;
        if (mutated && this.core && typeof this.core.saveAnnotations === 'function'
            && (canvasFrame === undefined || canvasFrame === this.core.currentFrame)) {
            this.core.saveAnnotations();
        }
        this.updateVisibilityButtonsUI();
        this.updateSidebarList();
        this.notifyObjectsChanged();
        if (this.core) this.core.render();
    }

    deleteSelection() {
        const obj = this.getSelectedObject();
        if (obj && this.selectedKeypointIndex !== null) {
            const deletedIndex = this.selectedKeypointIndex;
            obj.keypoints.splice(deletedIndex, 1);
            this.adjustIndicesAfterKeypointDelete(obj.id, deletedIndex);
            this.recomputeBbox(obj);
            this.core.saveAnnotations();
            this.updateVisibilityButtonsUI();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
        } else if (this.core.selectedObjectId) {
            const idx = (this.core.annotations.objects || []).findIndex(o => o.id === this.core.selectedObjectId);
            if (idx >= 0) {
                const removedId = this.core.annotations.objects[idx].id;
                this.core.annotations.objects.splice(idx, 1);
                this.core.selectedObjectId = null;
                if (this.hoveredKeypoint && this.hoveredKeypoint.objId === removedId) {
                    this.hoveredKeypoint = null;
                }
                this.core.saveAnnotations();
                this.updateSidebarList();
                this.notifyObjectsChanged();
                this.core.render();
            }
        }
    }

    materializeInstance(pt, cls) {
        const schema = this.getSchema(cls);
        const obj = {
            id: 'pose_' + Date.now() + '_' + Math.floor(Math.random() * 1000),
            type: 'keypoint',
            label: cls,
            bbox: null,
            keypoints: []
        };

        if (schema.points.length > 0) {
            const cols = Math.max(1, Math.ceil(Math.sqrt(schema.points.length)));
            schema.points.forEach((name, i) => {
                const dx = (i % cols) * 26 - ((cols - 1) * 13);
                const dy = Math.floor(i / cols) * 26 - ((Math.ceil(schema.points.length / cols) - 1) * 13);
                obj.keypoints.push({ name: name, x: pt.x + dx, y: pt.y + dy, v: 2 });
            });
            this.core.annotations.objects.push(obj);
            this.recomputeBbox(obj);
            this.core.selectedObjectId = obj.id;
            this.selectedKeypointIndex = null;
            this.isPlacingNewInstance = false;
            this.armedClass = null;
            this.core.saveAnnotations();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
            if (typeof window.showToast === 'function') {
                window.showToast('📍 Placed according to template, drag points to correct position', 2500);
            }
        } else {
            this.core.annotations.objects.push(obj);
            this.core.selectedObjectId = obj.id;
            this.selectedKeypointIndex = null;
            this.isPlacingNewInstance = false;
            this.armedClass = null;
            this.isFreeformAdding = true;
            this.activeNewInstance = obj;
            $('#btn-finish-pose-freeform').show();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
            if (typeof window.showToast === 'function') {
                window.showToast('No template set: Click canvas to add keypoints, Enter/Right-click/"Done" button to finish', 3500);
            }
        }
    }

    px(screenPx) {
        if (this.core && typeof this.core.screenToCanvasPx === 'function') {
            return this.core.screenToCanvasPx(screenPx);
        }
        return Math.max(0.5, screenPx / (this.core.zoom || 1.0));
    }

    hitTestKeypoint(pt, radiusPx) {
        const objects = this.core.annotations.objects || [];
        const r = this.px(radiusPx);
        let best = null, bestDist = Infinity;
        for (const obj of objects) {
            if (obj.type !== 'keypoint' || !obj.keypoints) continue;
            for (let i = 0; i < obj.keypoints.length; i++) {
                const kp = obj.keypoints[i];
                const d = Math.hypot(pt.x - kp.x, pt.y - kp.y);
                if (d <= r && d < bestDist) {
                    bestDist = d;
                    best = { obj, index: i };
                }
            }
        }
        return best;
    }

    onMouseDown(pt, e) {
        if (e.button === 1 || e.button === 2 || this.core.isSpacePressed) return;

        if (this.nameInputEl) return;

        if (this.isGkdtModeActive) {
            const cls = this.getSelectedClass();
            if (!cls) {
                if (typeof window.showToast === 'function') window.showToast('⚠️ Please select/create a category in the right Class Registry first!', 3000);
                return;
            }

            const currentFrame = (typeof this.core.currentFrame !== 'undefined')
                ? this.core.currentFrame : parseInt($('#frame-slider').val() || '0', 10);
            const requestFrame = currentFrame;
            const self = this;

            if (typeof window.showToast === 'function') {
                window.showToast('⚡ SAM 2.1 isolating target -> GKDT generating independent pose...', 4000);
            }

            $.ajax({
                url: '/api/gkdt_sam_pose_predict',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({
                    video_uuid: self.core.videoUuid,
                    frame_number: currentFrame,
                    class_label: cls,
                    point: { x: Math.round(pt.x), y: Math.round(pt.y) }
                }),
                success: function(res) {
                    if (self.core.currentFrame !== requestFrame) {
                        if (typeof window.showToast === 'function') {
                            window.showToast('Pose result discarded: the frame changed while it was running.', 3000);
                        }
                        return;
                    }
                    const poseValid = self.isValidPosePrediction(res.pose_object);
                    if (res.success && poseValid) {
                        self.core.annotations.objects.push(res.pose_object);
                        self.core.selectedObjectId = res.pose_object.id;
                        self.selectedKeypointIndex = null;

                        self.core.saveAnnotations();
                        self.updateSidebarList();
                        self.notifyObjectsChanged();
                        self.core.render();
                        if (typeof window.showToast === 'function') {
                            window.showToast(`✨ SAM 2.1 target isolation complete! Generated [${cls}] pose`, 2500);
                        }
                    } else {
                        const skipped = Math.max(0, Number(res.skipped_degenerate) || 0) +
                            ((res.success && res.pose_object) ? 1 : 0);
                        const msg = skipped
                            ? `Skipped ${skipped} degenerate pose prediction(s); nothing was added.`
                            : 'Recognition failed: ' + (res.message || 'Unknown error');
                        if (typeof window.showToast === 'function') window.showToast('⚠️ ' + msg, 3500);
                    }
                },
                error: function(xhr) {
                    const msg = xhr.responseJSON ? xhr.responseJSON.message : 'Server communication failed';
                    if (typeof window.showToast === 'function') window.showToast('⚠️ Error: ' + msg, 3500);
                }
            });
            return;
        }

        if (this.isFreeformAdding && this.activeNewInstance) {
            this.activeNewInstance.keypoints.push({ name: '', x: pt.x, y: pt.y, v: 2 });
            this.recomputeBbox(this.activeNewInstance);
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
            this.showNameInput(Math.max(8, Math.min(e.clientX + 8, window.innerWidth - 184)), e.clientY + 10, `point_${this.activeNewInstance.keypoints.length}`);
            return;
        }

        if (this.isPlacingNewInstance && this.armedClass) {
            this.materializeInstance(pt, this.armedClass);
            return;
        }

        const hit = this.hitTestKeypoint(pt, 10);
        if (hit) {
            this.core.selectedObjectId = hit.obj.id;
            this.selectedKeypointIndex = hit.index;
            this.isDraggingPoint = true;
            this.draggedKeypointIndex = hit.index;
            this.draggedPointSnapshot = {
                objId: hit.obj.id, index: hit.index,
                x: hit.obj.keypoints[hit.index].x, y: hit.obj.keypoints[hit.index].y
            };
            this.draggedPointStartPt = { x: pt.x, y: pt.y };
            this.draggedPointMoved = false;
            this.updateVisibilityButtonsUI();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
            return;
        }

        if (this.core.selectedObjectId || this.selectedKeypointIndex !== null) {
            this.core.selectedObjectId = null;
            this.selectedKeypointIndex = null;
            this.updateVisibilityButtonsUI();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
        }
    }

    onMouseMove(pt, e) {
        this.hoverPoint = pt;

        if (this.isDraggingPoint && this.draggedKeypointIndex !== null) {
            const obj = this.getSelectedObject();
            if (obj && this.draggedPointStartPt &&
                Math.hypot(pt.x - this.draggedPointStartPt.x,
                           pt.y - this.draggedPointStartPt.y) <= 0.5) {
                // Within the moved threshold the point must not snap to
                // the pointer; restore it if an earlier move applied.
                if (this.draggedPointMoved && this.draggedPointSnapshot &&
                    obj.keypoints[this.draggedKeypointIndex]) {
                    obj.keypoints[this.draggedKeypointIndex].x = this.draggedPointSnapshot.x;
                    obj.keypoints[this.draggedKeypointIndex].y = this.draggedPointSnapshot.y;
                    this.recomputeBbox(obj);
                    this.core.render();
                }
                return;
            }
            if (obj && obj.keypoints[this.draggedKeypointIndex]) {
                this.draggedPointMoved = true;
                obj.keypoints[this.draggedKeypointIndex].x = pt.x;
                obj.keypoints[this.draggedKeypointIndex].y = pt.y;
                this.recomputeBbox(obj);
                if (this.core.canvas) this.core.canvas.style.cursor = 'grabbing';
                this.core.render();
            }
            return;
        }

        if (this.isPlacingNewInstance || this.isFreeformAdding || this.isGkdtModeActive) {
            this.hoveredKeypoint = null;
            if (this.core.canvas) this.core.canvas.style.cursor = 'crosshair';
            this.core.render();
            return;
        }

        const hit = this.hitTestKeypoint(pt, 10);
        const nextHover = hit ? { objId: hit.obj.id, index: hit.index } : null;
        const changed = JSON.stringify(nextHover) !== JSON.stringify(this.hoveredKeypoint);
        this.hoveredKeypoint = nextHover;
        if (this.core.canvas) this.core.canvas.style.cursor = hit ? 'grab' : 'default';
        if (changed) this.core.render();
    }

    onMouseUp(pt, e) {
        if (this.isDraggingPoint) {
            const moved = this.draggedPointMoved;
            this.isDraggingPoint = false;
            const obj = this.getSelectedObject();
            if (obj && moved) {
                this.recomputeBbox(obj);
                this.core.saveAnnotations();
                this.updateSidebarList();
                this.notifyObjectsChanged();
            }
            this.draggedKeypointIndex = null;
            this.draggedPointSnapshot = null;
            this.draggedPointStartPt = null;
            this.draggedPointMoved = false;
            if (this.core.canvas) {
                if (this.isPlacingNewInstance || this.isFreeformAdding || this.isGkdtModeActive) {
                    this.core.canvas.style.cursor = 'crosshair';
                } else {
                    const hit = pt ? this.hitTestKeypoint(pt, 10) : null;
                    this.hoveredKeypoint = hit ? { objId: hit.obj.id, index: hit.index } : null;
                    this.core.canvas.style.cursor = hit ? 'grab' : 'default';
                }
            }
            this.core.render();
        }
    }

    onContextMenu(pt, e) {
        if (this.isFreeformAdding) { this.finishFreeformAdding(); return; }
        const hit = this.hitTestKeypoint(pt, 10);
        if (hit) {
            hit.obj.keypoints.splice(hit.index, 1);
            this.adjustIndicesAfterKeypointDelete(hit.obj.id, hit.index);
            this.recomputeBbox(hit.obj);
            this.core.saveAnnotations();
            this.updateVisibilityButtonsUI();
            this.updateSidebarList();
            this.notifyObjectsChanged();
            this.core.render();
        }
    }

    colorForVisibility(v) {
        if (v === 0) return '#94A3B8';
        if (v === 1) return '#F59E0B';
        return '#22C55E';
    }

    render(ctx, annotations, selectedId) {
        const objects = (annotations.objects || []).filter(o => o.type === 'keypoint');
        const zoom = this.core.zoom;

        objects.forEach(obj => {
            const isSelectedInstance = obj.id === selectedId;
            const isHoveredInstance = Boolean(this.hoveredKeypoint &&
                this.hoveredKeypoint.objId === obj.id);
            const classColor = this.getColorForClass(obj.label);

            if (obj.bbox && obj.bbox.length === 4) {
                const bx1 = parseFloat(obj.bbox[0]);
                const by1 = parseFloat(obj.bbox[1]);
                const bx2 = parseFloat(obj.bbox[2]);
                const by2 = parseFloat(obj.bbox[3]);

                if (!isNaN(bx1) && !isNaN(by1) && !isNaN(bx2) && !isNaN(by2)) {
                    ctx.save();
                    ctx.strokeStyle = classColor;
                    ctx.lineWidth = this.px(isSelectedInstance ? 2.0 : 1.0);
                    ctx.setLineDash(obj.occluded ? [this.px(6), this.px(4)] : [this.px(4), this.px(4)]);
                    ctx.globalAlpha = isSelectedInstance ? 0.9 : 0.4;
                    ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
                    ctx.restore();
                }
            }

            const kps = (obj.keypoints || []).map(k => ({
                name: k.name || '',
                x: parseFloat(k.x) || 0,
                y: parseFloat(k.y) || 0,
                v: (typeof k.v !== 'undefined') ? parseInt(k.v) : 2
            }));

            const byName = {};
            kps.forEach(k => { if (k.name) byName[k.name] = k; });

            const schema = this.getSchema(obj.label);
            let drewAnyEdge = false;

            const edgesToDraw = (schema && Array.isArray(schema.edges) && schema.edges.length > 0)
                ? schema.edges
                : (schema && Array.isArray(schema.skeleton) && schema.skeleton.length > 0 ? schema.skeleton : []);

            const isOneBased = edgesToDraw.some(([x, y]) => {
                const nx = parseInt(x), ny = parseInt(y);
                return (!isNaN(nx) && nx >= kps.length) || (!isNaN(ny) && ny >= kps.length);
            });

            const resolvePoint = (ref) => {
                if (ref === undefined || ref === null) return null;
                if (typeof ref === 'string' && byName[ref]) return byName[ref];
                const num = parseInt(ref);
                if (!isNaN(num)) {
                    if (isOneBased) {
                        if (num > 0 && num <= kps.length && kps[num - 1]) return kps[num - 1];
                    } else {
                        if (num >= 0 && num < kps.length && kps[num]) return kps[num];
                        if (num > 0 && num <= kps.length && kps[num - 1]) return kps[num - 1];
                    }
                }
                return null;
            };

            if (edgesToDraw.length > 0) {
                ctx.save();
                ctx.strokeStyle = classColor;
                ctx.lineWidth = this.px(isSelectedInstance ? 2.5 : 1.5);
                if (obj.occluded) ctx.setLineDash([this.px(6), this.px(4)]);
                ctx.globalAlpha = isSelectedInstance ? 0.95 : 0.7;
                edgesToDraw.forEach(([a, b]) => {
                    const pa = resolvePoint(a);
                    const pb = resolvePoint(b);
                    if (pa && pb && pa.v > 0 && pb.v > 0) {
                        ctx.beginPath();
                        ctx.moveTo(pa.x, pa.y);
                        ctx.lineTo(pb.x, pb.y);
                        ctx.stroke();
                        drewAnyEdge = true;
                    }
                });
                ctx.restore();
            }

            // Safe fallback: ONLY if standard 17-point pose, draw standard COCO connections instead of zigzag
            if (!drewAnyEdge && kps.length === 17) {
                const defaultEdges = this.getDefaultCOCO17Schema().edges;
                ctx.save();
                ctx.strokeStyle = classColor;
                ctx.lineWidth = this.px(isSelectedInstance ? 2.5 : 1.5);
                if (obj.occluded) ctx.setLineDash([this.px(6), this.px(4)]);
                ctx.globalAlpha = isSelectedInstance ? 0.95 : 0.7;
                defaultEdges.forEach(([a, b]) => {
                    const pa = byName[a] || resolvePoint(a);
                    const pb = byName[b] || resolvePoint(b);
                    if (pa && pb && pa.v > 0 && pb.v > 0) {
                        ctx.beginPath();
                        ctx.moveTo(pa.x, pa.y);
                        ctx.lineTo(pb.x, pb.y);
                        ctx.stroke();
                        drewAnyEdge = true;
                    }
                });
                ctx.restore();
            }

            if (this.core.labelVisible(isHoveredInstance, isSelectedInstance) && obj.bbox && obj.bbox.length === 4) {
                const labelText = this.core.labelTextFor(obj);
                const fontSize = this.px(11);
                ctx.save();
                ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
                const tw = ctx.measureText(labelText).width;
                const padX = this.px(5), tagH = fontSize + this.px(4);
                const lx = parseFloat(obj.bbox[0]) || 0, ly = Math.max(tagH, parseFloat(obj.bbox[1]) || 0);
                ctx.fillStyle = isSelectedInstance ? '#FFFFFF' : classColor;
                ctx.fillRect(lx, ly - tagH, tw + padX * 2, tagH);
                ctx.fillStyle = '#09090B';
                ctx.fillText(labelText, lx + padX, ly - this.px(3));
                ctx.restore();
            }

            kps.forEach((kp, idx) => {
                const v = kp.v;
                const isSelectedPoint = isSelectedInstance && idx === this.selectedKeypointIndex;
                const isDraggingPoint = isSelectedPoint && this.isDraggingPoint;
                const isHoveredPoint = isHoveredInstance && this.hoveredKeypoint.index === idx &&
                    !isSelectedPoint && !isDraggingPoint;
                const basePr = (this.core && this.core.pointRadius) ? this.core.pointRadius : 4;
                const radius = this.px(isDraggingPoint ? 7.5
                    : (isSelectedPoint ? 7.0
                    : (isHoveredPoint ? basePr + 2
                    : (isSelectedInstance ? 5.0 : basePr))));

                ctx.save();
                ctx.beginPath();
                ctx.arc(kp.x, kp.y, radius, 0, Math.PI * 2);
                ctx.fillStyle = this.colorForVisibility(v);
                ctx.globalAlpha = v === 0 ? 0.45 : (isSelectedInstance ? 1.0 : 0.85);
                ctx.fill();
                ctx.lineWidth = this.px(isDraggingPoint ? 2.5 : (isSelectedPoint ? 2.5 : (isHoveredPoint ? 2 : 1.2)));
                ctx.strokeStyle = isDraggingPoint ? '#38BDF8'
                    : (isSelectedPoint || isHoveredPoint ? '#ffffff' : '#09090B');
                ctx.globalAlpha = v === 0 ? 0.45 : 1.0;
                ctx.stroke();
                if (isSelectedPoint) {
                    ctx.beginPath();
                    ctx.arc(kp.x, kp.y, radius + this.px(1.25), 0, Math.PI * 2);
                    ctx.strokeStyle = '#09090B';
                    ctx.lineWidth = this.px(1);
                    ctx.globalAlpha = v === 0 ? 0.45 : 1.0;
                    ctx.stroke();
                }
                if (this.isFreeformAdding && this.activeNewInstance &&
                    this.activeNewInstance.id === obj.id && idx === kps.length - 1) {
                    ctx.beginPath();
                    ctx.arc(kp.x, kp.y, radius + this.px(2), 0, Math.PI * 2);
                    ctx.strokeStyle = '#38BDF8';
                    ctx.lineWidth = this.px(2);
                    ctx.globalAlpha = 1.0;
                    ctx.stroke();
                }
                ctx.globalAlpha = 1.0;
                if (isDraggingPoint) {
                    const fontSize = this.px(10);
                    ctx.font = `${fontSize}px "JetBrains Mono", monospace`;
                    const text = `(${Math.round(kp.x)}, ${Math.round(kp.y)})`;
                    const padX = this.px(5), padY = this.px(2);
                    const w = ctx.measureText(text).width + padX * 2;
                    const h = fontSize + padY * 2;
                    const bx = kp.x + radius + this.px(4), by = kp.y + radius + this.px(4);
                    ctx.fillStyle = 'rgba(9, 9, 11, 0.85)';
                    ctx.fillRect(bx, by, w, h);
                    ctx.fillStyle = '#F1F5F9';
                    ctx.fillText(text, bx + padX, by + h - padY - this.px(2));
                }
                if (isHoveredPoint) {
                    const fontSize = this.px(10);
                    ctx.font = `${fontSize}px "JetBrains Mono", monospace`;
                    const text = kp.name || `#${idx}`;
                    const padX = this.px(5), padY = this.px(2);
                    const w = ctx.measureText(text).width + padX * 2;
                    const h = fontSize + padY * 2;
                    const bx = kp.x + radius + this.px(4), by = kp.y - radius - h - this.px(4);
                    ctx.fillStyle = 'rgba(9, 9, 11, 0.90)';
                    ctx.fillRect(bx, by, w, h);
                    ctx.fillStyle = '#F1F5F9';
                    ctx.fillText(text, bx + padX, by + h - padY - this.px(2));
                }
                if (isSelectedInstance) {
                    const fontSize = this.px(10);
                    ctx.font = `${fontSize}px "JetBrains Mono", monospace`;
                    const nameText = kp.name || `#${idx}`;
                    const nx = kp.x + radius + this.px(3), ny = kp.y - radius - this.px(3);
                    ctx.strokeStyle = '#09090B';
                    ctx.lineWidth = this.px(1);
                    ctx.globalAlpha = 0.9;
                    ctx.strokeText(nameText, nx, ny);
                    ctx.fillStyle = '#ffffff';
                    ctx.fillText(nameText, nx, ny);
                }
                ctx.restore();
            });
        });

        if ((this.isPlacingNewInstance || this.isFreeformAdding || this.isGkdtModeActive) && this.hoverPoint) {
            ctx.save();
            ctx.strokeStyle = this.isGkdtModeActive ? '#EF4444' : '#F1F5F9';
            ctx.lineWidth = this.px(1.5);
            const s = this.px(10.0);
            ctx.beginPath();
            ctx.moveTo(this.hoverPoint.x - s, this.hoverPoint.y);
            ctx.lineTo(this.hoverPoint.x + s, this.hoverPoint.y);
            ctx.moveTo(this.hoverPoint.x, this.hoverPoint.y - s);
            ctx.lineTo(this.hoverPoint.x, this.hoverPoint.y + s);
            ctx.stroke();
            ctx.restore();
        }

        /* sidebar refreshed on data/selection/frame change, not per render (BUG-10) */
    }

    // ============================================================
    // ============================================================

    updateVisibilityButtonsUI() {
        const obj = this.getSelectedObject();
        const kp = (obj && this.selectedKeypointIndex !== null) ? obj.keypoints[this.selectedKeypointIndex] : null;
        const currentV = kp ? (kp.v ?? 2) : null;
        $('.task-pose [data-v]').each(function () {
            const v = parseInt($(this).data('v'));
            $(this).toggleClass('active', currentV !== null && v === currentV);
        });
        $('.task-pose [data-v]').prop('disabled', currentV === null);
    }

    updateSidebarList() {
        const countSpan = document.getElementById('pose-count');
        const listDiv = document.getElementById('pose-object-list');
        if (!listDiv) return;

        const objects = (this.core.annotations.objects || []).filter(o => o.type === 'keypoint');
        if (countSpan) countSpan.textContent = objects.length;

        listDiv.innerHTML = '';
        const self = this;
        if (!objects.length) {
            const empty = document.createElement('div');
            empty.className = 'text-muted small p-2';
            empty.textContent = 'No objects on this frame';
            listDiv.appendChild(empty);
        }

        objects.forEach((obj, idx) => {
            const isSelected = obj.id === this.core.selectedObjectId;
            const wrapper = document.createElement('div');
            wrapper.className = `mb-2 p-2 border rounded ${isSelected ? 'border-primary' : ''}`;
            wrapper.style.background = isSelected ? 'var(--bg-surface-secondary)' : 'var(--bg-surface)';
            wrapper.style.borderColor = isSelected ? 'var(--color-primary-accent)' : 'var(--border-color)';

            const header = document.createElement('div');
            header.className = 'd-flex justify-content-between align-items-center';
            header.style.cursor = 'pointer';

            const name = document.createElement('span');
            name.className = 'font-weight-bold small';
            const visibleCount = (obj.keypoints || []).filter(k => (k.v ?? 2) > 0).length;
            name.textContent = `#${idx + 1} [${obj.label}] · ${visibleCount}/${(obj.keypoints || []).length} pts`;
            header.appendChild(name);

            const delBtn = document.createElement('button');
            delBtn.className = 'btn btn-sm btn-danger py-0 px-2';
            delBtn.innerHTML = '<i class="bi bi-trash"></i>';
            delBtn.onclick = (e) => {
                e.stopPropagation();
                const i = self.core.annotations.objects.findIndex(o => o.id === obj.id);
                if (i >= 0) self.core.annotations.objects.splice(i, 1);
                if (self.core.selectedObjectId === obj.id) { self.core.selectedObjectId = null; self.selectedKeypointIndex = null; }
                if (self.hoveredKeypoint && self.hoveredKeypoint.objId === obj.id) self.hoveredKeypoint = null;
                self.core.saveAnnotations();
                self.updateSidebarList();
                self.notifyObjectsChanged();
                self.core.render();
            };
            const controls = document.createElement('span');
            controls.className = 'd-flex align-items-center';
            if (self.core && typeof self.core.appendObjectActionButtons === 'function') {
                self.core.appendObjectActionButtons(controls, obj);
            }
            controls.appendChild(delBtn);
            header.appendChild(controls);

            header.onclick = () => {
                self.core.selectedObjectId = obj.id;
                self.selectedKeypointIndex = null;
                self.updateVisibilityButtonsUI();
                self.updateSidebarList();
                self.notifyObjectsChanged();
                self.core.render();
            };
            wrapper.appendChild(header);

            if (isSelected) {
                const ptList = document.createElement('div');
                ptList.className = 'mt-2';
                (obj.keypoints || []).forEach((kp, kpIdx) => {
                    const row = document.createElement('div');
                    const isPtSelected = self.selectedKeypointIndex === kpIdx;
                    row.className = `d-flex justify-content-between align-items-center small py-1 px-2 mb-1 rounded ${isPtSelected ? 'pose-kpt-selected' : ''}`;
                    row.style.cursor = 'pointer';

                    const vBadge = { 0: '⚪', 1: '🟠', 2: '🟢' }[kp.v ?? 2] || '🟢';
                    const label = document.createElement('span');
                    label.textContent = `${vBadge} ${kp.name || ('point_' + kpIdx)}`;
                    row.appendChild(label);

                    const delPtBtn = document.createElement('i');
                    delPtBtn.className = 'bi bi-x-lg text-danger';
                    delPtBtn.style.cursor = 'pointer';
                    delPtBtn.onclick = (e) => {
                        e.stopPropagation();
                        obj.keypoints.splice(kpIdx, 1);
                        self.adjustIndicesAfterKeypointDelete(obj.id, kpIdx);
                        self.recomputeBbox(obj);
                        self.core.saveAnnotations();
                        self.updateVisibilityButtonsUI();
                        self.updateSidebarList();
                        self.notifyObjectsChanged();
                        self.core.render();
                    };
                    row.appendChild(delPtBtn);

                    row.onclick = () => {
                        self.selectedKeypointIndex = kpIdx;
                        self.updateVisibilityButtonsUI();
                        self.updateSidebarList();
                        self.notifyObjectsChanged();
                        self.core.render();
                    };

                    ptList.appendChild(row);
                });
                wrapper.appendChild(ptList);
            }

            listDiv.appendChild(wrapper);
        });
        if (!this.embedded && typeof window.renderAttributePanel === 'function') {
            window.renderAttributePanel(this.core.getSelectedObject ? this.core.getSelectedObject() : null);
        }
    }

    openSchemaEditor(label) {
        $('#pose-schema-modal').remove();

        const schema = this.getSchema(label);
        const self = this;

        const modal = $(`
            <div id="pose-schema-modal" class="keybind-modal-backdrop">
                <div class="keybind-modal-card" style="width: min(480px, calc(100vw - 24px)); text-align: left; max-height: 80vh; overflow-y: auto;">
                    <div class="keybind-modal-header">
                        <span>✏️ Point Template — <span class="target-class-pill" style="font-size:0.8rem;">${label}</span></span>
                        <button type="button" class="close ml-auto" id="pose-schema-close-x">&times;</button>
                    </div>
                    <div class="small text-muted mb-2">
                        This template only affects which points are automatically placed when clicking "Add Skeleton", not the only format restriction—
                        You can manually add/delete points at any time during annotation, the number is completely unlimited.
                    </div>

                    <div class="d-flex justify-content-between align-items-center mt-3 mb-1">
                        <b class="small text-uppercase text-info">Point List (Points)</b>
                        <button class="btn btn-xs btn-outline-success" id="pose-schema-load-coco17">Load COCO-17 example template</button>
                    </div>
                    <div id="pose-schema-points-list"></div>
                    <div class="input-group input-group-sm mt-2">
                        <input type="text" id="pose-schema-new-point" class="form-control tool-input" placeholder="New point name, e.g. head / hinge_a ...">
                        <div class="input-group-append">
                            <button class="btn btn-sm btn-outline-info" id="pose-schema-add-point">+ Add</button>
                        </div>
                    </div>

                    <div class="mt-3 mb-1"><b class="small text-uppercase text-info">Skeleton Connections (Bones, Optional)</b></div>
                    <div id="pose-schema-edges-list"></div>
                    <div class="input-group input-group-sm mt-2">
                        <select id="pose-schema-edge-a" class="form-control tool-input"></select>
                        <select id="pose-schema-edge-b" class="form-control tool-input"></select>
                        <div class="input-group-append">
                            <button class="btn btn-sm btn-outline-info" id="pose-schema-add-edge">+ Connect</button>
                        </div>
                    </div>

                    <div class="mt-3 mb-1"><b class="small text-uppercase text-info">Import / Export JSON</b></div>
                    <textarea id="pose-schema-json" class="form-control tool-input" rows="4" style="font-family: monospace; font-size: 0.75rem;"></textarea>
                    <div class="mt-1">
                        <button class="btn btn-xs btn-outline-secondary" id="pose-schema-apply-json">Apply JSON above</button>
                    </div>

                    <div class="keybind-modal-footer">
                        <button class="btn btn-sm btn-secondary mr-2" id="pose-schema-cancel">Close</button>
                        <button class="btn btn-sm btn-primary" id="pose-schema-save">Save Template</button>
                    </div>
                </div>
            </div>
        `);
        $('body').append(modal);
        modal.attr('tabindex','-1').focus();
        modal.on('keydown', function(e){ if(e.key==='Escape' && !e.isComposing && e.keyCode!==229){ e.preventDefault(); modal.remove(); } });

        const workingEdges = (schema.edges || []).map(e => {
            let a = e[0], b = e[1];
            if (typeof a === 'number' && schema.points[a]) a = schema.points[a];
            if (typeof b === 'number' && schema.points[b]) b = schema.points[b];
            return [String(a), String(b)];
        });
        let working = { points: [...schema.points], edges: workingEdges };

        function renderPoints() {
            const list = $('#pose-schema-points-list');
            list.empty();
            if (working.points.length === 0) {
                list.append('<div class="text-muted small">No points, manually add below, or load example template.</div>');
            }
            working.points.forEach((name, i) => {
                const row = $(`
                    <div class="d-flex align-items-center mb-1">
                        <span class="badge badge-secondary mr-2">${i + 1}</span>
                        <input type="text" class="form-control form-control-sm tool-input mr-2" value="${name}">
                        <i class="bi bi-x-lg text-danger" style="cursor:pointer;"></i>
                    </div>
                `);
                row.find('input').on('change', function () {
                    const oldName = working.points[i];
                    const newName = $(this).val().trim() || oldName;
                    working.edges.forEach(e => {
                        if (e[0] === oldName) e[0] = newName;
                        if (e[1] === oldName) e[1] = newName;
                    });
                    working.points[i] = newName;
                    renderEdgeSelectors();
                    renderEdges();
                    syncJsonBox();
                });
                row.find('i').on('click', function () {
                    const removed = working.points[i];
                    working.points.splice(i, 1);
                    working.edges = working.edges.filter(e => e[0] !== removed && e[1] !== removed);
                    renderPoints();
                    renderEdgeSelectors();
                    renderEdges();
                    syncJsonBox();
                });
                list.append(row);
            });
        }

        function renderEdgeSelectors() {
            const a = $('#pose-schema-edge-a').empty();
            const b = $('#pose-schema-edge-b').empty();
            working.points.forEach(p => {
                a.append(`<option value="${p}">${p}</option>`);
                b.append(`<option value="${p}">${p}</option>`);
            });
        }

        function renderEdges() {
            const list = $('#pose-schema-edges-list');
            list.empty();
            if (working.edges.length === 0) {
                list.append('<div class="text-muted small">No connections (connections only affect display, not annotation data).</div>');
            }
            working.edges.forEach((edge, i) => {
                const row = $(`
                    <div class="d-flex justify-content-between align-items-center small py-1">
                        <span>${edge[0]} — ${edge[1]}</span>
                        <i class="bi bi-x-lg text-danger" style="cursor:pointer;"></i>
                    </div>
                `);
                row.find('i').on('click', function () {
                    working.edges.splice(i, 1);
                    renderEdges();
                    syncJsonBox();
                });
                list.append(row);
            });
        }

        function syncJsonBox() {
            $('#pose-schema-json').val(JSON.stringify(working, null, 2));
        }

        renderPoints();
        renderEdgeSelectors();
        renderEdges();
        syncJsonBox();

        $('#pose-schema-add-point').on('click', function () {
            const input = $('#pose-schema-new-point');
            const val = input.val().trim();
            if (!val) return;
            if (working.points.includes(val)) {
                if (typeof window.showToast === 'function') window.showToast('⚠️ Point with same name already exists', 2000);
                return;
            }
            working.points.push(val);
            input.val('');
            renderPoints();
            renderEdgeSelectors();
            syncJsonBox();
        });
        $('#pose-schema-new-point').on('keydown', function (e) {
            if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); $('#pose-schema-add-point').click(); }
        });

        $('#pose-schema-add-edge').on('click', function () {
            const a = $('#pose-schema-edge-a').val();
            const b = $('#pose-schema-edge-b').val();
            if (!a || !b || a === b) return;
            const exists = working.edges.some(e => (e[0] === a && e[1] === b) || (e[0] === b && e[1] === a));
            if (exists) return;
            working.edges.push([a, b]);
            renderEdges();
            syncJsonBox();
        });

        $('#pose-schema-load-coco17').on('click', function () {
            working = {
                points: ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
                    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                    "left_wrist", "right_wrist", "left_hip", "right_hip",
                    "left_knee", "right_knee", "left_ankle", "right_ankle"],
                edges: [["right_ankle", "right_knee"], ["right_knee", "right_hip"], ["left_ankle", "left_knee"],
                    ["left_knee", "left_hip"], ["right_hip", "left_hip"], ["right_shoulder", "right_hip"],
                    ["left_shoulder", "left_hip"], ["right_shoulder", "left_shoulder"], ["right_shoulder", "right_elbow"],
                    ["left_shoulder", "left_elbow"], ["right_elbow", "right_wrist"], ["left_elbow", "left_wrist"],
                    ["right_eye", "left_eye"], ["nose", "right_eye"], ["nose", "left_eye"],
                    ["right_eye", "right_ear"], ["left_eye", "left_ear"]]
            };
            renderPoints();
            renderEdgeSelectors();
            renderEdges();
            syncJsonBox();
            if (typeof window.showToast === 'function') window.showToast('COCO-17 example loaded (not saved yet, can continue editing)', 2000);
        });

        $('#pose-schema-apply-json').on('click', function () {
            try {
                const parsed = JSON.parse($('#pose-schema-json').val());
                if (!Array.isArray(parsed.points)) throw new Error('points must be an array');
                working = { points: parsed.points, edges: Array.isArray(parsed.edges) ? parsed.edges : [] };
                renderPoints();
                renderEdgeSelectors();
                renderEdges();
                if (typeof window.showToast === 'function') window.showToast('JSON applied (not saved yet)', 1800);
            } catch (e) {
                if (typeof window.showToast === 'function') window.showToast('⚠️ JSON format error: ' + e.message, 3000);
            }
        });

        $('#pose-schema-save').on('click', () => {
            self.saveSchema(label, working);
            if (typeof window.showToast === 'function') window.showToast(`✅ [${label}] template saved (${working.points.length} points)`, 2000);
            modal.remove();
            self.core.render();
        });
        $('#pose-schema-cancel, #pose-schema-close-x').on('click', () => modal.remove());
    }
}