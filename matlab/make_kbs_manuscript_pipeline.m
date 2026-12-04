function pipeline = make_kbs_manuscript_pipeline(loadCheckpoint, inferWithModel)
%MAKE_KBS_MANUSCRIPT_PIPELINE Bind prepared-radar operations to genuine weights.
%   The supplied handles wrap the study's checkpoint loader and model call.

    assert(isa(loadCheckpoint, 'function_handle') && isa(inferWithModel, 'function_handle'), ...
        'Supply the original checkpoint loader and inference functions.');
    pipeline = make_kbs_reference_pipeline(@kbs_screen_prepared_radar, ...
        @kbs_detect_radar_events, @predictFromCheckpoint);

    function predicted = predictFromCheckpoint(conditions, frozen, spec)
        assert(isfile(frozen.CheckpointFile), 'The frozen fold checkpoint file is missing.');
        model = loadCheckpoint(frozen.CheckpointFile, frozen, spec);
        predicted = inferWithModel(model, conditions, frozen, spec);
    end
end
