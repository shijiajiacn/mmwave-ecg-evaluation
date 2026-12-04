function spec = kbs_fold_spec(fold)
%KBS_FOLD_SPEC Held-out participant IDs and fixed shifts for the primary dataset.

    groups = {
        [4 9 13 18 26 31 35]
        [2 6 12 21 24 29 33]
        [1 8 15 17 25 30 34]
        [3 7 11 20 22 27 32]
        [5 10 14 16 19 23 28]
    };
    lagSamples = [19 21 20 23 18];
    detectorValues = [
        72 0.12 0.40 1.50
        76 0.10 0.40 1.40
        68 0.14 0.35 1.50
        80 0.12 0.45 1.60
        72 0.10 0.35 1.40
    ];
    fold = string(fold);
    assert(isscalar(fold) && ismember(fold, "F" + string(1:5)), ...
        'Fold must be F1, F2, F3, F4, or F5.');
    index = find(fold == "F" + string(1:5));

    spec.Fold = fold;
    spec.HeldOutParticipantID = compose("P%02d", groups{index}(:));
    spec.TrainingParticipantID = setdiff(compose("P%02d", (1:35).'), ...
        spec.HeldOutParticipantID, 'stable');
    spec.SampleRate = 200;
    spec.WindowSamples = 2048;
    spec.SegmentSamples = 1024;
    spec.LagSamples = lagSamples(index);
    spec.Polarity = 1;
    spec.ConditionDetector = detectorParameters(detectorValues(index, :));
    spec.ScreeningDetector = detectorParameters([72 0.12 0.40 1.50]);
    spec.ScreeningMaxRRCV = 0.30;
    spec.ScreeningSDOverMAD = 3;
    spec.ScreeningMaxPhaseJumpRad = 1;
    spec.MaskSigmaSamples = 6;
    spec.RRNormalization = [0.8 0.3];
    spec.HRNormalization = [75 25];
    spec.RhythmClip = [-2 2];
    spec.AmplitudeScaleClip = [0.5 2];
    spec.DDIMCandidates = [10 20 30 50];
    spec.DDIMPCCTolerance = 0.001;
    spec.DDIMSteps = 30;
    spec.Eta = 0;
    spec.InferenceSeed = 3103;
    spec.TargetNormalization = "detrend_then_per_segment_maximum_absolute_value";
end

function detector = detectorParameters(values)
    detector.MinPeakDistanceSamples = values(1);
    detector.MinProminence = values(2);
    detector.MinRRSec = values(3);
    detector.MaxRRSec = values(4);
end
