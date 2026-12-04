function [events, candidateIntervals] = kbs_detect_radar_events(waveform, detector, sampleRate)
%KBS_DETECT_RADAR_EVENTS Manuscript-based radar event detection.
%   This implementation retains the longest contiguous admissible interval
%   run (earliest on a tie). The paper gives thresholds, not this rule.

    validateattributes(waveform, {'numeric'}, {'real', 'finite', 'vector'});
    waveform = double(waveform(:));
    if numel(waveform) < 3 || all(waveform == waveform(1))
        events = zeros(0, 1);
        candidateIntervals = zeros(0, 1);
        return
    end
    [~, peaks] = findpeaks(waveform, ...
        'MinPeakDistance', detector.MinPeakDistanceSamples, ...
        'MinPeakProminence', detector.MinProminence);
    candidateIntervals = diff(peaks(:)) / sampleRate;
    admissible = candidateIntervals >= detector.MinRRSec & candidateIntervals <= detector.MaxRRSec;
    changes = diff([false; admissible; false]);
    firstInterval = find(changes == 1);
    afterLastInterval = find(changes == -1);
    if isempty(firstInterval)
        events = zeros(0, 1);
        return
    end
    [~, run] = max(afterLastInterval - firstInterval);
    events = peaks(firstInterval(run):afterLastInterval(run));
    events = events(:);
end
