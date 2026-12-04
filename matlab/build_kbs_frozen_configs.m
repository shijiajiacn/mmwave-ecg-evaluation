function frozenFiles = build_kbs_frozen_configs(records, outputDirectory)
%BUILD_KBS_FROZEN_CONFIGS Export original fold settings to MAT files for Stage A.
%   Supply five records ordered F1 to F5. Each has Frozen settings and
%   SourceParticipantIDs recovered from the original experimental records.

    assert(isstruct(records) && numel(records) == 5 && ...
        all(isfield(records, {'Frozen', 'SourceParticipantIDs'})), 'Supply five original fold records.');
    outputDirectory = string(outputDirectory);
    assert(isscalar(outputDirectory) && isfolder(outputDirectory), 'Choose an existing output directory.');
    folds = "F" + string((1:5).');
    frozenFiles = fullfile(outputDirectory, "frozen_" + folds + ".mat");
    assert(~any(isfile(frozenFiles)), 'Choose a directory without existing fold files.');

    expectedFields = {'Fold', 'TrainingParticipantID', 'LagSamples', 'Polarity', ...
        'ConditionDetector', 'InnerValidationParticipantID', 'CheckpointFile', ...
        'DDIMSteps', 'Eta', 'InferenceSeed'};
    provenanceByFold = cell(5, 1);
    for index = 1:5
        spec = kbs_fold_spec(folds(index));
        frozen = records(index).Frozen;
        assert(isstruct(frozen) && isscalar(frozen) && all(isfield(frozen, expectedFields)), ...
            'One fold is missing required archived settings.');
        assert(isequal(string(frozen.Fold), spec.Fold) && ...
            isequal(sort(string(frozen.TrainingParticipantID(:))), sort(spec.TrainingParticipantID)), ...
            'Archived fold or outer-training IDs do not match Table 4.');
        assert(isequal(double(frozen.LagSamples), spec.LagSamples) && ...
            isequal(double(frozen.Polarity), spec.Polarity) && ...
            isequal(orderfields(frozen.ConditionDetector), orderfields(spec.ConditionDetector)), ...
            'Archived lag, polarity, or condition detector differs from the manuscript.');
        assert(isequal(double(frozen.DDIMSteps), spec.DDIMSteps) && ...
            isequal(double(frozen.Eta), spec.Eta) && ...
            isequal(double(frozen.InferenceSeed), spec.InferenceSeed), ...
            'Archived DDIM settings differ from the reported primary run.');
        assert(isfile(frozen.CheckpointFile), 'An archived fold checkpoint file is missing.');

        provenance = check_kbs_fold_provenance(spec.Fold, records(index).SourceParticipantIDs);
        innerIDs = check_kbs_inner_validation(spec.Fold, frozen.InnerValidationParticipantID);
        assert(isequal(innerIDs, provenance.InnerValidation), ...
            'The frozen inner-validation IDs differ from the source record.');
        provenanceByFold{index} = provenance;
    end

    % Verify all five inputs before exporting any of the files.
    for index = 1:5
        Frozen = records(index).Frozen;
        Provenance = provenanceByFold{index};
        save(frozenFiles(index), 'Frozen', 'Provenance');
    end
end
