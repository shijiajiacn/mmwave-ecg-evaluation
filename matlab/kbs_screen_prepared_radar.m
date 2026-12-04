function [continuousRadar, windows] = kbs_screen_prepared_radar(radarManifest, spec)
%KBS_SCREEN_PREPARED_RADAR Screen windows after radar heartbeat extraction.
%   Loads a RadarOnly structure. See README.txt
%   for the input schema and the screening conventions of this implementation.

    recordCount = height(radarManifest);
    assert(recordCount > 0, 'Supply at least one radar recording.');
    continuousRadar = radarManifest(:, {'ParticipantID', 'RecordingID'});
    continuousRadar.Radar = cell(recordCount, 1);
    tables = cell(recordCount, 1);
    fields = {'CardiacWaveform'; 'PhaseDifference'; 'SampleRate'; 'WindowStartSamples'};
    for index = 1:recordCount
        saved = load(radarManifest.RadarFile(index), 'RadarOnly');
        record = saved.RadarOnly;
        assert(isstruct(record) && isscalar(record) && isequal(sort(fieldnames(record)), sort(fields)), ...
            'Expected a scalar RadarOnly structure containing only the documented radar inputs.');
        assert(isequal(double(record.SampleRate), spec.SampleRate), 'Expected radar sampled at 200 Hz.');
        validateattributes(record.CardiacWaveform, {'numeric'}, {'vector', 'real', 'finite', 'nonempty'});
        validateattributes(record.PhaseDifference, {'numeric'}, ...
            {'vector', 'real', 'finite', 'numel', numel(record.CardiacWaveform)});
        radar = double(record.CardiacWaveform(:));
        phase = double(record.PhaseDifference(:));
        starts = double(record.WindowStartSamples(:));
        validateattributes(starts, {'double'}, {'nonempty', 'finite', 'integer', 'positive'});
        assert(numel(unique(starts)) == numel(starts) && ...
            max(starts) + spec.WindowSamples - 1 <= numel(radar), ...
            'Candidate starts must be unique and index complete radar windows.');

        continuousRadar.Radar{index} = radar;
        count = numel(starts);
        dispersion = false(count, 1);
        highCV = false(count, 1);
        phaseJump = false(count, 1);
        insufficient = false(count, 1);
        for windowIndex = 1:count
            samples = starts(windowIndex) + (0:spec.WindowSamples - 1);
            phaseWindow = phase(samples);
            phaseMAD = median(abs(phaseWindow - median(phaseWindow)));
            dispersion(windowIndex) = std(phaseWindow) > spec.ScreeningSDOverMAD * phaseMAD;
            phaseJump(windowIndex) = max(abs(diff(phaseWindow))) > spec.ScreeningMaxPhaseJumpRad;
            [events, intervals] = kbs_detect_radar_events(radar(samples), spec.ScreeningDetector, spec.SampleRate);
            insufficient(windowIndex) = numel(events) < 3;
            if ~insufficient(windowIndex)
                highCV(windowIndex) = std(intervals) / mean(intervals) > spec.ScreeningMaxRRCV;
            end
        end
        accepted = ~(dispersion | highCV | phaseJump | insufficient);
        recording = string(radarManifest.RecordingID(index));
        participant = string(radarManifest.ParticipantID(index));
        windowID = recording + "/" + string(starts);
        tables{index} = table(repmat(participant, count, 1), repmat(recording, count, 1), ...
            windowID, starts, accepted, dispersion, highCV, phaseJump, insufficient, ...
            'VariableNames', {'ParticipantID', 'RecordingID', 'WindowID', 'StartSample', 'Accepted', ...
            'RejectPhaseDispersion', 'RejectIntervalCV', 'RejectPhaseJump', 'RejectInsufficientEvents'});
    end
    windows = vertcat(tables{:});
end
