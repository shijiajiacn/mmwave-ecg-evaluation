function targets = prepare_kbs_ecg_targets(targets, sampleRate, detrendECG)
%PREPARE_KBS_ECG_TARGETS Normalize detrended ECG on the scoring side.
%   ECG is an aligned, segment-keyed cell column. If detrending has already
%   been applied on the original record grid, pass @(signal) signal.

    spec = kbs_fold_spec("F1");
    assert(sampleRate == spec.SampleRate && istable(targets) && ...
        ismember('ECG', targets.Properties.VariableNames) && iscell(targets.ECG) && ...
        iscolumn(targets.ECG), 'Expected an aligned ECG cell column at 200 Hz.');
    assert(isa(detrendECG, 'function_handle'), 'Pass the applicable ECG detrending function.');
    for index = 1:height(targets)
        signal = targets.ECG{index};
        validateattributes(signal, {'numeric'}, {'vector', 'real', 'finite', 'numel', spec.SegmentSamples});
        processed = detrendECG(double(signal(:)));
        validateattributes(processed, {'numeric'}, {'vector', 'real', 'finite', 'numel', spec.SegmentSamples});
        scale = max(abs(processed));
        assert(scale > 0, 'A zero-amplitude ECG segment cannot be maximum-absolute normalized.');
        targets.ECG{index} = processed(:) / scale;
    end
end
