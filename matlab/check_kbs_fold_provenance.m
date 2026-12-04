function provenance = check_kbs_fold_provenance(fold, sourceParticipantIDs)
%CHECK_KBS_FOLD_PROVENANCE Check the participant lists recovered from actual run records.
%   This checks membership, not the contents of the source files.

    spec = kbs_fold_spec(fold);
    roles = {'LagPairs', 'ConditionDetectorRadar', 'TrainingTargets', 'InnerValidation'};
    assert(isstruct(sourceParticipantIDs) && isscalar(sourceParticipantIDs) && ...
        all(isfield(sourceParticipantIDs, roles)), 'Supply the recorded participant IDs for all four roles.');

    provenance.Fold = spec.Fold;
    for index = 1:numel(roles)
        role = roles{index};
        ids = sourceParticipantIDs.(role);
        ids = sort(unique(string(ids(:))));
        assert(~isempty(ids) && all(ismember(ids, spec.TrainingParticipantID)), ...
            'Fold %s: %s contains a participant outside this outer-training set.', ...
            char(spec.Fold), role);
        provenance.(role) = ids;
    end
end
