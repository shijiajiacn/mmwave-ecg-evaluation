function audit = run_radar_only_inference(fold, radarManifest, frozenFile, predictionFile, pipeline)
%RUN_RADAR_ONLY_INFERENCE Reference entry point. Supply the original radar and model functions.
%   Generates and saves one fold's held-out predictions. No reference ECG
%   input is accepted. See README.txt for the function and data interfaces.

    spec = kbs_fold_spec(fold);
    manifestColumns = {'ParticipantID', 'RecordingID', 'RadarFile'};
    assert(istable(radarManifest) && ...
        isequal(sort(radarManifest.Properties.VariableNames), sort(manifestColumns)), ...
        'Use a radar-only manifest with ParticipantID, RecordingID, and RadarFile.');
    radarManifest.ParticipantID = checkedTextColumn(radarManifest.ParticipantID, height(radarManifest));
    radarManifest.RecordingID = checkedTextColumn(radarManifest.RecordingID, height(radarManifest));
    radarManifest.RadarFile = checkedTextColumn(radarManifest.RadarFile, height(radarManifest));
    assert(isequal(sort(unique(radarManifest.ParticipantID)), sort(spec.HeldOutParticipantID)), ...
        'The radar manifest must contain exactly the seven held-out participants for this fold.');
    assert(height(unique(radarManifest(:, manifestColumns(1:2)))) == height(radarManifest), ...
        'Each participant and recording pair must appear once.');

    [~, ~, extension] = fileparts(predictionFile);
    assert(strcmpi(extension, '.mat') && ~isfile(predictionFile), ...
        'Choose a new .mat path for this fold''s predictions.');
    saved = load(frozenFile, 'Frozen');
    frozen = saved.Frozen;
    assert(isequal(string(frozen.Fold), spec.Fold) && ...
        isequal(sort(string(frozen.TrainingParticipantID(:))), sort(spec.TrainingParticipantID)) && ...
        isequal(double(frozen.LagSamples), spec.LagSamples) && ...
        isequal(double(frozen.Polarity), spec.Polarity), ...
        'The frozen metadata do not match the outer-training split or calibration in the paper.');
    assert(isequal(orderfields(frozen.ConditionDetector), orderfields(spec.ConditionDetector)), ...
        'The frozen condition detector does not match the fold-specific paper configuration.');
    assert(isequal(double(frozen.DDIMSteps), spec.DDIMSteps) && isequal(double(frozen.Eta), spec.Eta) && ...
        isequal(double(frozen.InferenceSeed), spec.InferenceSeed), ...
        'Use the primary reference-run DDIM settings from the supplement.');
    innerValidationIDs = check_kbs_inner_validation(fold, frozen.InnerValidationParticipantID);
    assert(isfile(frozen.CheckpointFile), 'The frozen model checkpoint is missing.');

    [continuousRadar, windows] = pipeline.PreprocessAndScreenRadar(radarManifest, spec);
    windowKeys = {'ParticipantID', 'WindowID'};
    assert(istable(windows) && all(ismember([windowKeys, {'Accepted'}], windows.Properties.VariableNames)), ...
        'The original screening function must return ParticipantID, WindowID, and Accepted.');
    windows.ParticipantID = checkedTextColumn(windows.ParticipantID, height(windows));
    windows.WindowID = checkedTextColumn(windows.WindowID, height(windows));
    assert(all(ismember(windows.ParticipantID, spec.HeldOutParticipantID)) && ...
        height(unique(windows(:, windowKeys))) == height(windows) && ...
        islogical(windows.Accepted) && iscolumn(windows.Accepted), ...
        'Screening must return unique held-out window keys and one logical flag per window.');
    accepted = windows(windows.Accepted, :);
    assert(~isempty(accepted), 'No radar window passed screening in this fold.');

    % Apply the training-derived shift to continuous radar before extraction.
    alignedRadar = pipeline.ApplyContinuousCalibration(continuousRadar, frozen, spec);
    [segments, conditions] = pipeline.BuildRadarConditions(alignedRadar, accepted, frozen, spec);
    segmentKeys = [windowKeys, {'SegmentIndex'}];
    assert(istable(segments) && all(ismember(segmentKeys, segments.Properties.VariableNames)), ...
        'Condition construction must return ParticipantID, WindowID, and SegmentIndex.');
    segments = segments(:, segmentKeys);
    segments.ParticipantID = checkedTextColumn(segments.ParticipantID, height(segments));
    segments.WindowID = checkedTextColumn(segments.WindowID, height(segments));
    assert(isnumeric(segments.SegmentIndex) && iscolumn(segments.SegmentIndex) && ...
        all(ismember(segments.SegmentIndex, [1 2])), 'SegmentIndex must be 1 or 2.');
    segments.SegmentIndex = double(segments.SegmentIndex);
    expected = [accepted(:, windowKeys); accepted(:, windowKeys)];
    expected.SegmentIndex = [ones(height(accepted), 1); 2 * ones(height(accepted), 1)];
    assert(isequal(sortrows(segments, segmentKeys), sortrows(expected, segmentKeys)), ...
        'Each accepted radar window must produce exactly its first and second 1024-point segments.');

    numSegments = height(segments);
    validateattributes(conditions, {'single', 'double'}, ...
        {'real', 'finite', 'size', [numSegments 5 spec.SegmentSamples]});
    predicted = pipeline.PredictECG(conditions, frozen, spec);
    validateattributes(predicted, {'single', 'double'}, ...
        {'real', 'finite', 'size', [numSegments spec.SegmentSamples]});

    ids = segments.WindowID + "/" + string(segments.SegmentIndex);
    Predictions = table(repmat(spec.Fold, numSegments, 1), segments.ParticipantID, ids, ...
        num2cell(predicted, 2), segments.WindowID, segments.SegmentIndex, ...
        'VariableNames', {'Fold', 'ParticipantID', 'SegmentID', 'ECG', 'WindowID', 'SegmentIndex'});
    Audit.Fold = spec.Fold;
    Audit.TrainingParticipantID = spec.TrainingParticipantID;
    Audit.HeldOutParticipantID = spec.HeldOutParticipantID;
    Audit.LagSamples = spec.LagSamples;
    Audit.Polarity = spec.Polarity;
    Audit.ConditionDetector = spec.ConditionDetector;
    Audit.InnerValidationParticipantID = innerValidationIDs;
    Audit.TargetNormalization = spec.TargetNormalization;
    Audit.DDIMSteps = frozen.DDIMSteps;
    Audit.Eta = frozen.Eta;
    Audit.InferenceSeed = frozen.InferenceSeed;
    Audit.CandidateWindows = height(windows);
    Audit.AcceptedWindows = height(accepted);
    Audit.PredictedSegments = numSegments;
    save(predictionFile, 'Predictions', 'Audit');
    audit = Audit;
end

function values = checkedTextColumn(values, numRows)
    values = string(values);
    assert(isequal(size(values), [numRows 1]) && ...
        all(~ismissing(values) & strlength(values) > 0), 'Expected a nonempty text identifier per row.');
end
