function [summary, foldScores, participantScores, segmentScores] = ...
    score_ecg_waveforms(predictions, references)
%SCORE_ECG_WAVEFORMS Score paired, already-generated ECG predictions.
%   Both inputs are nonempty MATLAB tables with Fold, ParticipantID,
%   SegmentID, and ECG columns. ECG is a cell column with one finite,
%   real 1024-point vector per row.
%
%   Generate all held-out predictions before loading the reference ECG.
%   Supply waveforms on the same time grid and amplitude scale, with the
%   study's preprocessing already applied. This module handles waveform
%   scoring and aggregation. PRD is expressed as a percentage and SNR in dB.

    if nargin ~= 2
        error('score_ecg_waveforms:InputCount', ...
            'Pass the prediction table and the matching reference ECG table.');
    end

    keyNames = {'Fold', 'ParticipantID', 'SegmentID'};
    predictions = validateAndSort(predictions, keyNames, 'predictions');
    references = validateAndSort(references, keyNames, 'references');
    keys = predictions(:, keyNames);
    if ~isequal(keys, references(:, keyNames))
        error('score_ecg_waveforms:Pairing', ...
            'Predictions and references must contain the same unique fold, participant, and segment keys.');
    end

    foldAssignments = unique(keys(:, {'ParticipantID', 'Fold'}));
    if height(foldAssignments) ~= numel(unique(foldAssignments.ParticipantID))
        error('score_ecg_waveforms:FoldAssignment', ...
            'Each held-out participant must belong to a single fold.');
    end

    predicted = vertcat(predictions.ECG{:});
    reference = vertcat(references.ECG{:});
    residual = predicted - reference;
    errorEnergy = sum(residual.^2, 2);
    referenceEnergy = sum(reference.^2, 2);

    predictedCentered = predicted - mean(predicted, 2);
    referenceCentered = reference - mean(reference, 2);
    pccDenominator = sqrt(sum(predictedCentered.^2, 2) .* sum(referenceCentered.^2, 2));

    segmentScores = keys;
    segmentScores.PCC = sum(predictedCentered .* referenceCentered, 2) ./ pccDenominator;
    segmentScores.RMSE = sqrt(mean(residual.^2, 2));
    segmentScores.MAE = mean(abs(residual), 2);
    segmentScores.PRD = 100 * sqrt(errorEnergy ./ referenceEnergy);
    segmentScores.SNR = 10 * log10(referenceEnergy ./ errorEnergy);

    % Keep undefined values visible instead of dropping test segments.
    % PCC is undefined for a constant trace. A zero-energy reference makes
    % PRD and SNR undefined. A perfect match to a nonzero reference yields
    % +Inf SNR.
    segmentScores.PRD(referenceEnergy == 0) = NaN;
    segmentScores.SNR(referenceEnergy == 0) = NaN;

    metricNames = {'PCC', 'RMSE', 'MAE', 'PRD', 'SNR'};
    participantScores = averageScores(segmentScores, {'Fold', 'ParticipantID'}, metricNames);
    foldScores = averageScores(participantScores, {'Fold'}, metricNames);

    foldValues = foldScores{:, metricNames};
    summary = table(string(metricNames(:)), mean(foldValues, 1).', ...
        std(foldValues, 0, 1).', 'VariableNames', {'Metric', 'Mean', 'SD'});

    if nargout == 0
        disp(foldScores);
        disp(summary);
    end
end

function records = validateAndSort(records, keyNames, label)
    requiredNames = [keyNames, {'ECG'}];
    if ~istable(records) || height(records) == 0 || ...
            ~all(ismember(requiredNames, records.Properties.VariableNames))
        error('score_ecg_waveforms:TableShape', ...
            '%s must be a nonempty table with Fold, ParticipantID, SegmentID, and ECG.', label);
    end

    records = records(:, requiredNames);
    records.Properties.RowNames = {};
    for k = 1:numel(keyNames)
        key = keyNames{k};
        values = strtrim(string(records.(key)));
        if ~iscolumn(values) || any(ismissing(values) | strlength(values) == 0)
            error('score_ecg_waveforms:BadKey', ...
                '%s.%s must be a column of nonempty identifiers.', label, key);
        end
        records.(key) = values;
    end

    if height(unique(records(:, keyNames))) ~= height(records)
        error('score_ecg_waveforms:DuplicateKey', ...
            '%s contains a duplicate fold, participant, and segment key.', label);
    end

    if ~iscell(records.ECG) || ~iscolumn(records.ECG) || ...
            ~all(cellfun(@(x) isnumeric(x) && isreal(x) && isvector(x) && ...
            numel(x) == 1024 && all(isfinite(x(:))), records.ECG))
        error('score_ecg_waveforms:BadWaveform', ...
            '%s.ECG must contain one finite real 1024-point vector per row.', label);
    end
    records.ECG = cellfun(@(x) double(x(:).'), records.ECG, 'UniformOutput', false);
    records = sortrows(records, keyNames);
end

function averages = averageScores(scores, groupNames, metricNames)
    [groupIndex, averages] = findgroups(scores(:, groupNames));
    for k = 1:numel(metricNames)
        metric = metricNames{k};
        averages.(metric) = splitapply(@mean, scores.(metric), groupIndex);
    end
end
