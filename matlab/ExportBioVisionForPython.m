% ExportBioVisionForPython.m
% Run ONCE in MATLAB Online. No retraining required.
% Exports numeric properties of the original, trained MATLAB SVM so Python
% can evaluate the existing decision function without a MATLAB license.
%
% IMPORTANT: MATLAB's HOG and Python's HOG can differ. This exporter also
% records a reference preprocessed eye and its MATLAB HOG vector so that
% the Python app can report numerical compatibility.

clc;
modelPath = fullfile(matlabdrive(), 'BioVisionSVM.mat');
assert(isfile(modelPath), 'Missing BioVisionSVM.mat on MATLAB Drive.');
S = load(modelPath, 'svmModel', 'cfg');
M = S.svmModel;
cfg = S.cfg;

% Raw SVM parameters. SupportVectors are *already standardized* by MATLAB.
supportVectors = double(M.SupportVectors);
supportVectorLabels = double(M.SupportVectorLabels(:));
alpha = double(M.Alpha(:));
bias = double(M.Bias);
mu = double(M.Mu(:)');
sigma = double(M.Sigma(:)');
kernelScale = double(M.KernelParameters.Scale);
kernelFunction = char(M.KernelParameters.Function);
classNames = cellstr(string(M.ClassNames));

assert(size(supportVectors, 1) == numel(alpha));
assert(size(supportVectors, 1) == numel(supportVectorLabels));
assert(size(supportVectors, 2) == numel(mu));
assert(ismember(lower(kernelFunction), {'gaussian','rbf'}), ...
    'Only RBF / Gaussian SVM is supported by this Python exporter.');

imgSize = double(cfg.imgSize(:)');
hogCellSize = double(cfg.hogCellSize(:)');
claheClip = double(cfg.claheClip);
claheTiles = double(cfg.claheTiles(:)');

% The calibration function returned by fitPosterior transforms a 2-column
% raw score matrix [-margin,+margin] to a 2-column posterior matrix.
% Export sampled calibration so arbitrary anonymous handles need not be
% interpreted or executed in Python.
posteriorRaw = linspace(-15, 15, 4001)';
posteriorPositive = [];
scoreTransformName = 'none';
try
    if isa(M.ScoreTransform, 'function_handle')
        post = M.ScoreTransform([-posteriorRaw, posteriorRaw]);
        assert(size(post,2) == 2 && all(isfinite(post(:))));
        posteriorPositive = double(post(:,2));
        scoreTransformName = 'sampled_function';
    else
        scoreTransformName = char(string(M.ScoreTransform));
    end
catch e
    warning('Posterior calibration sampling failed: %s', e.message);
    posteriorPositive = [];
    scoreTransformName = 'unavailable';
end

% IMPORTANT: This sample is an actual MATLAB feature pipeline reference.
% The export script uses the same final preprocessing as the training script.
validationImage = uint8([]);
validationHOG = double([]);
validationLabel = '';
validationScores = double([]);
validationSource = '';
folders = {fullfile(matlabdrive(),'open'), fullfile(matlabdrive(),'closed')};
for j = 1:numel(folders)
    if ~isfolder(folders{j}), continue; end
    ds = imageDatastore(folders{j}, 'IncludeSubfolders',true);
    if ~isempty(ds.Files)
        validationSource = ds.Files{1};
        im = imread(validationSource);
        if size(im,3)==3, im=rgb2gray(im); end
        im = imresize(im, cfg.imgSize);
        validationImage = adapthisteq(im, 'ClipLimit',cfg.claheClip, ...
            'NumTiles',cfg.claheTiles);
        validationHOG = double(extractHOGFeatures(validationImage, ...
            'CellSize',cfg.hogCellSize));
        [label, score] = predict(M,validationHOG);
        validationLabel = char(string(label));
        validationScores = double(score(:)');
        break;
    end
end

% Two MATLAB-class samples per folder, preserving the complete original
% input -> GUI enhancement -> train preprocessing -> HOG pipeline. Python
% must reproduce BOTH image and feature vectors before live predictions.
validationRawEyes = uint8(zeros(128,128,0));
validationProcessedEyes = uint8(zeros(64,64,0));
validationHOGs = zeros(0,size(supportVectors,2));
validationLabels = cell(0,1);
validationScoresAll = zeros(0,2);
validationClasses = cell(0,1);
validationSources = cell(0,1);
folderClassNames = {'open','closed'};
for j = 1:numel(folders)
    if ~isfolder(folders{j}), continue; end
    ds = imageDatastore(folders{j}, 'IncludeSubfolders',true);
    for k = 1:min(2,numel(ds.Files))
        samplePath = ds.Files{k};
        sample = imread(samplePath);
        if size(sample,3)==3, sample = rgb2gray(sample); end
        raw = im2uint8(imresize(sample,[128 128]));
        enhanced = adapthisteq(im2double(raw), ...
            'ClipLimit',0.01,'NumTiles',[4 4]);
        enhanced = imadjust(enhanced,[],[],1.1);
        enhanced = im2uint8(enhanced);
        proc = imresize(enhanced,cfg.imgSize);
        proc = adapthisteq(proc,'ClipLimit',cfg.claheClip, ...
            'NumTiles',cfg.claheTiles);
        features = double(extractHOGFeatures(proc,'CellSize',cfg.hogCellSize));
        [guess,sc] = predict(M,features);
        validationRawEyes(:,:,end+1) = raw;
        validationProcessedEyes(:,:,end+1) = proc;
        validationHOGs(end+1,:) = features;
        validationLabels{end+1,1} = char(string(guess));
        validationClasses{end+1,1} = folderClassNames{j};
        validationScoresAll(end+1,:) = double(sc(:)');
        validationSources{end+1,1} = samplePath;
    end
end

outputPath = fullfile(matlabdrive(), 'BioVisionExport.mat');
save(outputPath, 'supportVectors', 'supportVectorLabels', 'alpha', ...
    'bias','mu','sigma','kernelScale','kernelFunction','classNames', ...
    'imgSize','hogCellSize','claheClip','claheTiles', ...
    'posteriorRaw','posteriorPositive','scoreTransformName', ...
    'validationImage','validationHOG','validationLabel','validationScores', ...
    'validationSource', 'validationRawEyes', 'validationProcessedEyes', ...
    'validationHOGs','validationLabels','validationScoresAll', ...
    'validationClasses','validationSources', '-v7');

fprintf('\n[DONE] Exported trained model (not retrained): %s\n',outputPath);
fprintf('[INFO] %d support vectors x %d HOG predictors\n', ...
    size(supportVectors,1),size(supportVectors,2));
fprintf('[INFO] Class order: %s -> %s\n',classNames{1},classNames{2});
fprintf('[INFO] End-to-end MATLAB reference cases: %d\n',size(validationHOGs,1));
fprintf('[INFO] Posterior transform: %s\n', scoreTransformName);
if ~isempty(validationHOG)
    fprintf('[INFO] MATLAB feature-reference sample included.\n');
else
    fprintf('[WARN] No sample image found in open/ or closed/; HOG parity cannot be tested.\n');
end
fprintf('\nNEXT: Download BioVisionExport.mat from MATLAB Drive, and place it\n');
fprintf('in BioVision_Studio/models/ on your PC. Run python app.py.\n');
