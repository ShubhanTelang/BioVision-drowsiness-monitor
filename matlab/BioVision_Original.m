% BioVision.m — BioVision Live Drowsiness Detection (Hardware-in-the-Loop)
% Author: Shreeya Joshi

%% ─── LOAD MODEL FROM MATLAB DRIVE ──────────────────────────────────────────
modelPath = fullfile(matlabdrive(), 'BioVisionSVM.mat');
assert(isfile(modelPath), ...
    'ERROR: BioVisionSVM.mat not found on MATLAB Drive. Run TrainBioVisionModel.m first.');

load(modelPath, 'svmModel', 'cfg');
fprintf('[INFO] Model loaded from MATLAB Drive.\n');
fprintf('[INFO] HOG cell: [%d %d]  |  CLAHE clip: %.3f  |  Input: %dx%d\n', ...
    cfg.hogCellSize(1), cfg.hogCellSize(2), cfg.claheClip, cfg.imgSize(1), cfg.imgSize(2));

%% ─── CAMERA SETUP ───────────────────────────────────────────────────────────
cam = webcam();
availRes = cam.AvailableResolutions;
target   = '640x480';
if any(strcmp(availRes, target))
    cam.Resolution = target;
    fprintf('[INFO] Camera resolution set to 640x480.\n');
else
    cam.Resolution = availRes{end};
    fprintf('[WARN] 640x480 not supported. Using: %s\n', cam.Resolution);
end

%% ─── DETECTOR SETUP ─────────────────────────────────────────────────────────
faceDetector                = vision.CascadeObjectDetector('FrontalFaceCART');
faceDetector.MinSize        = [80, 80];
faceDetector.MergeThreshold = 4;
eyeDetector                 = vision.CascadeObjectDetector('EyePairBig');

%% ─── DROWSINESS STATE MACHINE ───────────────────────────────────────────────
CONSEC_FRAMES_ALERT = 20;
closedCount         = 0;
alertActive         = false;
fpsSmooth           = 30;

%% ─── FIGURE SETUP ───────────────────────────────────────────────────────────
fig  = figure('Name',            'BioVision — Drowsiness Monitor', ...
              'NumberTitle',     'off', ...
              'MenuBar',         'none', ...
              'CloseRequestFcn', @(~,~) closeFigure());
hImg = imshow(zeros(480, 640, 3, 'uint8'));
title('BioVision HIL  |  Close window to stop', 'FontSize', 11);

fig.UserData = struct('running', true);

fprintf('[INFO] BioVision running. Close the figure window to stop.\n');

%% ─── MAIN INFERENCE LOOP ────────────────────────────────────────────────────
while ishandle(fig) && fig.UserData.running

    %% Capture frame
    try
        t0    = tic;
        frame = snapshot(cam);
        gray  = rgb2gray(frame);
    catch
        break;
    end

    eyeLabel   = 'NO_FACE';
    confidence = 0;
    eyeROI     = [];

    %% Step 1 — Detect face
    try
        faceBBox = step(faceDetector, gray);
    catch
        faceBBox = [];
    end

    if ~isempty(faceBBox)
        [~, bigIdx] = max(faceBBox(:,3) .* faceBBox(:,4));
        faceBox     = faceBBox(bigIdx, :);

        %% Step 2 — Detect eye pair within face region
        try
            faceGray = imcrop(gray, faceBox);
            eyeBBox  = step(eyeDetector, faceGray);
        catch
            eyeBBox = [];
        end

        if ~isempty(eyeBBox)
            [~, bigEye] = max(eyeBBox(:,3) .* eyeBBox(:,4));
            eb    = eyeBBox(bigEye, :);
            eb(1) = eb(1) + faceBox(1) - 1;
            eb(2) = eb(2) + faceBox(2) - 1;
            eyeROI = eb;
        else
            % Anatomical fallback — skips forehead, targets eye band only
            x      = faceBox(1);
            y      = faceBox(2) + round(faceBox(4) * 0.22);
            w      = faceBox(3);
            h      = round(faceBox(4) * 0.33);
            eyeROI = [x, y, w, h];
        end

        %% Step 3 — Preprocess and classify
        try
            eyeCrop = imcrop(gray, eyeROI);
            if ~isempty(eyeCrop) && all(size(eyeCrop) > 0)
                processed         = preprocessEye(eyeCrop, cfg);
                hogFeat           = extractHOGFeatures(processed, 'CellSize', cfg.hogCellSize);
                [eyeLabel, score] = predict(svmModel, hogFeat);
                eyeLabel          = char(eyeLabel);
                confidence        = max(score);
            end
        catch
            eyeLabel   = 'NO_FACE';
            confidence = 0;
        end
    end

    %% Step 4 — Drowsiness state machine
    if strcmp(eyeLabel, 'closed')
        closedCount = closedCount + 1;
    else
        closedCount = max(0, closedCount - 2);
    end
    alertActive = (closedCount >= CONSEC_FRAMES_ALERT);

    %% Step 5 — Render frame
    if ~ishandle(fig) || ~fig.UserData.running
        break;
    end

    try
        elapsed   = toc(t0);
        fpsSmooth = 0.9 * fpsSmooth + 0.1 * (1 / max(elapsed, 0.001));
        annotated = renderOverlay(frame, eyeROI, eyeLabel, confidence, ...
                                  alertActive, closedCount, CONSEC_FRAMES_ALERT, fpsSmooth);
        set(hImg, 'CData', annotated);
        drawnow limitrate;
    catch
        break;
    end

end

%% ─── CLEANUP ────────────────────────────────────────────────────────────────
fprintf('[INFO] BioVision stopped.\n');
if exist('cam', 'var') && isvalid(cam)
    clear cam;
end
if ishandle(fig)
    delete(fig);
end

%% ════════════════════════════════════════════════════════════════════════════
%                           LOCAL HELPER FUNCTIONS
%  ════════════════════════════════════════════════════════════════════════════

function closeFigure()
% Called when user clicks X — signals loop to stop cleanly.
    f = gcf;
    if ishandle(f) && isstruct(f.UserData) && isfield(f.UserData, 'running')
        f.UserData.running = false;
    end
end

function out = preprocessEye(img, cfg)
% Identical pipeline to training — cfg from model file guarantees parity.
    if size(img, 3) == 3
        img = rgb2gray(img);
    end
    img = imresize(img, cfg.imgSize);
    img = adapthisteq(img, ...
        'ClipLimit', cfg.claheClip, ...
        'NumTiles',  cfg.claheTiles);
    out = img;
end

function annotated = renderOverlay(frame, eyeROI, label, conf, ...
                                   alert, count, threshold, fps)
    annotated = frame;

    %% Bounding box + classification label
    if ~isempty(eyeROI)
        if alert
            boxColor = 'red';
        elseif strcmp(label, 'closed')
            boxColor = 'yellow';
        else
            boxColor = 'green';
        end
        annotated = insertShape(annotated, 'Rectangle', eyeROI, ...
            'Color', boxColor, 'LineWidth', 2);
        annotated = insertText(annotated, [eyeROI(1), max(1, eyeROI(2) - 18)], ...
            sprintf('%s  %.0f%%', upper(label), conf * 100), ...
            'FontSize', 12, 'BoxColor', boxColor, 'TextColor', 'black');
    end

    %% Drowsiness progress bar
    barMaxW = 220;
    barFill = round((min(count, threshold) / threshold) * barMaxW);
    annotated = insertShape(annotated, 'FilledRectangle', [10 445 barMaxW 18], ...
        'Color', [50 50 50], 'Opacity', 0.65);
    if barFill > 0
        if alert
            barRGB = [220 40 40];
        elseif count > threshold * 0.5
            barRGB = [220 160 20];
        else
            barRGB = [40 200 100];
        end
        annotated = insertShape(annotated, 'FilledRectangle', [10 445 barFill 18], ...
            'Color', barRGB, 'Opacity', 0.9);
    end
    annotated = insertText(annotated, [238 446], 'Drowsiness', ...
        'FontSize', 11, 'BoxOpacity', 0, 'TextColor', 'white');

    %% FPS counter
    annotated = insertText(annotated, [10 10], sprintf('%.1f FPS', fps), ...
        'FontSize', 13, 'BoxOpacity', 0, 'TextColor', 'white');

    %% Full-frame DROWSY alert
    if alert
        annotated = insertText(annotated, [140 200], '  DROWSY — WAKE UP!  ', ...
            'FontSize', 32, 'BoxColor', 'red', 'TextColor', 'white');
    end
end