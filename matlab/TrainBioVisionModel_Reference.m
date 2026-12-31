function TrainBioVisionModel_Reference(datasetRoot, outputDir)
% Reference reconstruction of the documented training settings.
% NOT the recovered historical TrainBioVisionModel.m file and NOT run to
% produce the supplied archived model. Requires documented dataset access.
% Example:
% TrainBioVisionModel_Reference(fullfile(matlabdrive()), fullfile(matlabdrive(),'training-output'))
%
% Unlike the historical augmentation-before-cross-validation procedure,
% this reference separates source images before selecting augmented rows.
% This avoids duplicates of the same source crossing selection folds, but
% does NOT guarantee participant-disjoint evaluation.
if nargin < 1 || isempty(datasetRoot), datasetRoot = fullfile(matlabdrive()); end
if nargin < 2 || isempty(outputDir), outputDir = fullfile(datasetRoot,'training-output'); end
outFile = fullfile(outputDir,'BioVisionSVM_retrained.mat');
assert(~isfile(outFile),'Refusing to overwrite an existing model: %s',outFile);
assert(isfolder(fullfile(datasetRoot,'open')) && isfolder(fullfile(datasetRoot,'closed')), ...
    'Provide open/ and closed/ folders under datasetRoot.');
rng(42,'twister');
cfg = struct('imgSize',[64 64],'hogCellSize',[8 8],'claheClip',0.01, ...
             'claheTiles',[8 8],'augmentationFactor',6);
openDS = imageDatastore(fullfile(datasetRoot,'open'),'IncludeSubfolders',true);
closedDS = imageDatastore(fullfile(datasetRoot,'closed'),'IncludeSubfolders',true);
nOpen = numel(openDS.Files); nClosed = numel(closedDS.Files);
assert(nOpen>=5 && nClosed>=5,'Five-fold validation needs at least five source images per class.');
files = [openDS.Files; closedDS.Files];
Y = categorical([repmat({'open'},nOpen,1);repmat({'closed'},nClosed,1)],{'open','closed'});
n = numel(files); a = cfg.augmentationFactor;
Xaug = zeros(n*a,1764,'single');
for i=1:n
    im = imread(files{i});
    if size(im,3)==3, im=rgb2gray(im); end
    im = im2uint8(im);
    assert(ismatrix(im),'Expected an eye patch: %s',files{i});
    for j=1:a
        variant=im;
        if j>1
            variant = im2uint8(min(max(im2double(variant)*(0.75+0.50*rand),0),1));
            if rand<0.35, variant=imgaussfilt(variant,0.4+0.8*rand); end
            if rand<0.5, variant=fliplr(variant); end
            % modest random border crop (not a model-derived eye crop)
            [h,w]=size(variant);
            dy = floor(rand*0.06*h); dx = floor(rand*0.06*w);
            variant=variant(1+dy:h-dy,1+dx:w-dx);
        end
        variant=imresize(variant,cfg.imgSize);
        variant=adapthisteq(variant,'ClipLimit',cfg.claheClip,'NumTiles',cfg.claheTiles);
        feature=extractHOGFeatures(variant,'CellSize',cfg.hogCellSize);
        assert(numel(feature)==1764,'Unexpected HOG descriptor size.');
        Xaug((i-1)*a+j,:)=single(feature);
    end
end
Yaug=repelem(Y,a);
sourceID=repelem((1:n)',a);
originalRows=1:a:n*a;
Cgrid=[0.1 0.5 1 5 10];
folds=cvpartition(Y,'KFold',5);
scores=zeros(numel(Cgrid),5);
for c=1:numel(Cgrid)
    for k=1:5
        tr=training(folds,k); te=test(folds,k);
        trainRows=tr(sourceID);
        mdl=fitcsvm(Xaug(trainRows,:),Yaug(trainRows), ...
            'KernelFunction','gaussian','KernelScale','auto','Standardize',true, ...
            'BoxConstraint',Cgrid(c),'ClassNames',categorical({'open';'closed'},{'open','closed'}));
        yhat=predict(mdl,Xaug(originalRows(te),:));
        scores(c,k)=mean(yhat==Y(te));
    end
end
[~,best]=max(mean(scores,2));
base=fitcsvm(Xaug,Yaug,'KernelFunction','gaussian','KernelScale','auto', ...
    'Standardize',true,'BoxConstraint',Cgrid(best), ...
    'ClassNames',categorical({'open';'closed'},{'open','closed'}));
svmModel=compact(fitPosterior(base));
trainingRecord=struct('sourceCounts',[nOpen nClosed],'candidateC',Cgrid, ...
    'foldAccuracy',scores,'selectedC',Cgrid(best),'seed',42, ...
    'scope','Source-image-held-out selection; subject IDs were not available.');
if ~isfolder(outputDir), mkdir(outputDir); end
save(outFile,'svmModel','cfg','trainingRecord','-v7');
fprintf('Saved separate reference-trained model: %s\n',outFile);
fprintf('Mean source-image fold accuracy (for these provided data only): %.4f\n',mean(scores(best,:)));
fprintf('Independent participant-level and alarm evaluation still required.\n');
end
