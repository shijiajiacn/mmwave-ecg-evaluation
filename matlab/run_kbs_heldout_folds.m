function [predictionFiles, audits] = run_kbs_heldout_folds(radarManifests, frozenFiles, outputDirectory, pipeline)
%RUN_KBS_HELDOUT_FOLDS Generate and save all five primary held-out predictions.
%   Radar manifests and frozen files must be ordered F1 through F5.
%   The scoring stage runs separately and takes the reference ECG path.

    assert(iscell(radarManifests) && numel(radarManifests) == 5 && ...
        all(cellfun(@istable, radarManifests)), 'Supply five radar manifest tables.');
    frozenFiles = string(frozenFiles(:));
    assert(numel(frozenFiles) == 5 && numel(unique(frozenFiles)) == 5 && ...
        all(isfile(frozenFiles)), 'Supply five different, existing frozen-settings files.');

    stages = {'PreprocessAndScreenRadar', 'ApplyContinuousCalibration', ...
        'BuildRadarConditions', 'PredictECG'};
    assert(isstruct(pipeline) && isscalar(pipeline) && all(isfield(pipeline, stages)), ...
        'Supply the four original radar and model callbacks listed in README.txt.');
    for index = 1:numel(stages)
        assert(isa(pipeline.(stages{index}), 'function_handle'), ...
            'Each pipeline field must be a function handle.');
    end

    outputDirectory = string(outputDirectory);
    assert(isscalar(outputDirectory) && isfolder(outputDirectory), ...
        'Supply an existing directory for the five prediction files.');
    folds = "F" + string((1:5).');
    predictionFiles = fullfile(outputDirectory, "predictions_" + folds + ".mat");
    assert(~any(isfile(predictionFiles)), 'Choose a directory without existing fold prediction files.');

    audits = cell(5, 1);
    for index = 1:5
        audits{index} = run_radar_only_inference(folds(index), radarManifests{index}, ...
            frozenFiles(index), predictionFiles(index), pipeline);
    end
end
