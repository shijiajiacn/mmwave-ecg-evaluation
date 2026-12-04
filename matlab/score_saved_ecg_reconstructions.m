function [summary, foldScores, participantScores, segmentScores] = ...
    score_saved_ecg_reconstructions(predictionFiles, referenceFile, prepareReference)
%SCORE_SAVED_ECG_RECONSTRUCTIONS Open held-out reference ECG only in the scoring stage.
%   prepareReference applies the original scoring-side target preprocessing
%   when needed. It must preserve row keys and the prediction time grid.

    predictionFiles = string(predictionFiles);
    assert(numel(predictionFiles) == 5 && numel(unique(predictionFiles)) == 5, ...
        'Supply five distinct .mat prediction files, one per outer fold.');
    assert(isa(prepareReference, 'function_handle'), ...
        'Supply the original reference ECG preparation function or an explicit identity function.');

    keys = {'Fold', 'ParticipantID', 'SegmentID'};
    columns = [keys, {'ECG'}];
    foldPredictions = cell(5, 1);
    seen = strings(5, 1);
    for index = 1:5
        saved = load(predictionFiles(index), 'Predictions', 'Audit');
        spec = kbs_fold_spec(saved.Audit.Fold);
        predictions = saved.Predictions(:, columns);
        assert(~isempty(predictions) && all(string(predictions.Fold) == spec.Fold) && ...
            all(ismember(string(predictions.ParticipantID), spec.HeldOutParticipantID)) && ...
            height(unique(predictions(:, keys))) == height(predictions) && ...
            height(predictions) == saved.Audit.PredictedSegments && ...
            height(predictions) == 2 * saved.Audit.AcceptedWindows, ...
            'A fold prediction file has invalid keys or conflicts with its screening counts.');
        seen(index) = spec.Fold;
        foldPredictions{index} = predictions;
    end
    assert(numel(unique(seen)) == 5, 'Expected one prediction file for each of F1 through F5.');
    predictions = vertcat(foldPredictions{:});

    % This is the first reference ECG read. All five prediction files are already loaded.
    saved = load(referenceFile, 'References');
    references = prepareReference(saved.References, 200);
    [summary, foldScores, participantScores, segmentScores] = ...
        score_ecg_waveforms(predictions, references);
end
