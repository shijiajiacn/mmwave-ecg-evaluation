function [participantIDs, selectedSteps] = check_kbs_inner_validation(fold, validationParticipantIDs, validationPCC)
%CHECK_KBS_INNER_VALIDATION Check recorded inner membership against the outer split.
%   IDs must come from the original experiment. Optional PCC values must
%   come from the original inner-validation run in candidate order.

    spec = kbs_fold_spec(fold);
    participantIDs = sort(unique(string(validationParticipantIDs(:))));
    assert(~isempty(participantIDs) && all(ismember(participantIDs, spec.TrainingParticipantID)), ...
        'Every inner-validation participant must belong to this fold''s outer-training set.');
    selectedSteps = [];
    if nargin == 3
        validateattributes(validationPCC, {'numeric'}, {'real', 'finite', 'vector', 'numel', 4, '>=', -1, '<=', 1});
        pcc = double(validationPCC(:)).';
        withinTolerance = max(pcc) - pcc <= spec.DDIMPCCTolerance + eps;
        selectedSteps = min(spec.DDIMCandidates(withinTolerance));
    end
end
