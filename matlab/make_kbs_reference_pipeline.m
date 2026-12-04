function pipeline = make_kbs_reference_pipeline(preprocessRadar, detectRadarEvents, predictECG)
%MAKE_KBS_REFERENCE_PIPELINE Compose the documented radar-side reference steps.
%   Supply the original preprocessing/screening, event detector, and model
%   inference as function handles. The callbacks receive radar-derived inputs.

    assert(all(cellfun(@(f) isa(f, 'function_handle'), {preprocessRadar, detectRadarEvents, predictECG})), ...
        'Supply callbacks for radar preprocessing, radar detection, and model prediction.');
    pipeline.PreprocessAndScreenRadar = preprocessRadar;
    pipeline.ApplyContinuousCalibration = @calibrateRadar;
    pipeline.BuildRadarConditions = @buildConditions;
    pipeline.PredictECG = predictECG;

    function [segments, conditions] = buildConditions(aligned, windows, ~, spec)
        recordKeys = {'ParticipantID', 'RecordingID'};
        assert(all(ismember([recordKeys, {'StartSample'}], windows.Properties.VariableNames)), ...
            'Accepted windows must include RecordingID and one-based StartSample on the 200 Hz grid.');
        windows.RecordingID = string(windows.RecordingID);
        [found, recordingIndex] = ismember(windows(:, recordKeys), aligned(:, recordKeys));
        assert(all(found), 'An accepted window does not match a continuous radar recording.');
        validateattributes(windows.StartSample, {'numeric'}, ...
            {'real', 'finite', 'column', 'integer', 'positive'});

        numWindows = height(windows);
        segmentCount = 2 * numWindows;
        indices = repelem((1:numWindows).', 2);
        segments = windows(indices, {'ParticipantID', 'WindowID'});
        segments.SegmentIndex = repmat([1; 2], numWindows, 1);
        conditions = zeros(segmentCount, 5, spec.SegmentSamples);
        for windowIndex = 1:numWindows
            radar = aligned.Radar{recordingIndex(windowIndex)};
            first = double(windows.StartSample(windowIndex));
            last = first + spec.WindowSamples - 1;
            assert(last <= numel(radar), 'An accepted radar window extends outside the valid shifted recording.');
            samples = radar(first:last);
            for segmentIndex = 1:2
                offset = (segmentIndex - 1) * spec.SegmentSamples;
                waveform = samples(offset + (1:spec.SegmentSamples));
                peakLocations = detectRadarEvents(waveform(:), spec.ConditionDetector, spec.SampleRate);
                channels = conditionChannels(waveform, peakLocations, spec);
                rowIndex = 2 * (windowIndex - 1) + segmentIndex;
                conditions(rowIndex, :, :) = reshape(channels, [1 5 spec.SegmentSamples]);
            end
        end
    end
end

function aligned = calibrateRadar(recordings, ~, spec)
    keys = {'ParticipantID', 'RecordingID'};
    assert(istable(recordings) && all(ismember([keys, {'Radar'}], recordings.Properties.VariableNames)) && ...
        iscell(recordings.Radar) && iscolumn(recordings.Radar), ...
        'Continuous radar requires ParticipantID, RecordingID, and a Radar cell column.');
    aligned = recordings(:, [keys, {'Radar'}]);
    aligned.ParticipantID = string(aligned.ParticipantID);
    aligned.RecordingID = string(aligned.RecordingID);
    assert(height(unique(aligned(:, keys))) == height(aligned), 'Recording keys must be unique.');

    % Eq. (8): a positive lag advances continuous radar, with no padding.
    for index = 1:height(aligned)
        samples = aligned.Radar{index};
        validateattributes(samples, {'numeric'}, {'real', 'finite', 'vector'});
        assert(numel(samples) > spec.LagSamples, 'Radar recording is shorter than the calibration shift.');
        aligned.Radar{index} = spec.Polarity * double(samples((1 + spec.LagSamples):end));
    end
end

function channels = conditionChannels(waveform, peakLocations, spec)
    validateattributes(peakLocations, {'numeric'}, {'real', 'finite', 'vector', ...
        'integer', '>=', 1, '<=', spec.SegmentSamples});
    peaks = double(peakLocations(:)).';
    assert(numel(peaks) >= 2 && all(diff(peaks) > 0), ...
        'Expected at least two distinct, increasing radar events. Use the original fallback if needed.');
    samples = 1:spec.SegmentSamples;
    rrSamples = mean(diff(peaks));
    rrSeconds = rrSamples / spec.SampleRate;
    heartRate = 60 / rrSeconds;

    adjusted = waveform(:).';
    for index = 2:(numel(peaks) - 1)
        first = ceil((peaks(index - 1) + peaks(index)) / 2);
        last = ceil((peaks(index) + peaks(index + 1)) / 2) - 1;
        cycle = first:last;
        amplitude = prctile(abs(adjusted(cycle)), 95);
        scale = clipTo(1 / (amplitude + eps), spec.AmplitudeScaleClip);
        adjusted(cycle) = adjusted(cycle) * scale;
    end

    phase = zeros(size(samples));
    for index = 1:(numel(peaks) - 1)
        cycle = peaks(index):(peaks(index + 1) - 1);
        phase(cycle) = (cycle - peaks(index)) / (peaks(index + 1) - peaks(index));
    end
    before = samples < peaks(1);
    after = samples >= peaks(end);
    phase(before) = clipTo(1 + (samples(before) - peaks(1)) / rrSamples, [0 1]);
    phase(after) = clipTo((samples(after) - peaks(end)) / rrSamples, [0 1]);

    offsets = (samples - peaks(:)) / spec.MaskSigmaSamples;
    mask = min(1, sum(exp(-0.5 * offsets.^2), 1));
    normalizedRR = (rrSeconds - spec.RRNormalization(1)) / spec.RRNormalization(2);
    normalizedHR = (heartRate - spec.HRNormalization(1)) / spec.HRNormalization(2);
    rrChannel = repmat(clipTo(normalizedRR, spec.RhythmClip), size(samples));
    hrChannel = repmat(clipTo(normalizedHR, spec.RhythmClip), size(samples));
    channels = [adjusted; phase; mask; rrChannel; hrChannel];
end

function values = clipTo(values, bounds)
    values = min(max(values, bounds(1)), bounds(2));
end
