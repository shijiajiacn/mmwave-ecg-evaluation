function import_kbs_radar_predictions(radarPredictionsFile, scoringInputFile)
%IMPORT_KBS_RADAR_PREDICTIONS Convert the radar-only Python output to scorer tables.

    assert(~isfile(scoringInputFile), 'Choose a new scorer MAT path.');
    saved = load(radarPredictionsFile, 'Fold', 'ParticipantID', 'WindowID', ...
        'SegmentIndex', 'SampleIndex', 'PredictionECG', 'CandidateWindows');
    spec = kbs_fold_spec(string(saved.Fold));
    participant = string(saved.ParticipantID(:));
    window = string(saved.WindowID(:));
    segment = double(saved.SegmentIndex(:));
    sample = saved.SampleIndex(:);
    count = numel(participant);
    validateattributes(saved.PredictionECG, {'single', 'double'}, ...
        {'real', 'finite', 'size', [count spec.SegmentSamples]});
    assert(isequal(sort(unique(participant)), sort(spec.HeldOutParticipantID)) && ...
        numel(window) == count && numel(segment) == count && numel(unique(sample)) == count && ...
        all(ismember(segment, [1 2])), 'Unexpected participant or segment keys in Python output.');

    segmentID = window + "/" + string(segment);
    keys = table(participant, window, segment);
    assert(height(unique(keys)) == count && ...
        height(unique(keys(:, {'participant', 'window'}))) * 2 == count, ...
        'Expected both segments of every radar window.');
    validateattributes(saved.CandidateWindows, {'numeric'}, ...
        {'scalar', 'real', 'integer', '>=', count / 2});

    Predictions = table(repmat(spec.Fold, count, 1), participant, segmentID, ...
        num2cell(saved.PredictionECG, 2), window, segment, sample, ...
        'VariableNames', {'Fold', 'ParticipantID', 'SegmentID', 'ECG', 'WindowID', 'SegmentIndex', 'SampleIndex'});
    Audit.Fold = spec.Fold;
    Audit.CandidateWindows = double(saved.CandidateWindows);
    Audit.AcceptedWindows = count / 2;
    Audit.PredictedSegments = count;
    save(scoringInputFile, 'Predictions', 'Audit');
end
