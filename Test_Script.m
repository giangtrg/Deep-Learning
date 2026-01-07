clc; clear; close all;

%% 1. LOAD MODEL
modelFile = 'Model_ResNet18.mat';

if ~exist(modelFile, 'file')
    [f, p] = uigetfile('*.mat', 'Chọn file Model_ResNet18.mat');
    if f == 0, return; end
    modelFile = fullfile(p, f);
end

data = load(modelFile);
myNet = data.myNet;
inputSize = myNet.Layers(1).InputSize(1:2);
faceDetector = vision.CascadeObjectDetector();

%% 2. CHỌN ẢNH VÀ TEST
while true
    [fileName, pathName] = uigetfile({'*.jpg;*.png;*.jpeg;*.bmp'}, 'Choose Image');
    if isequal(fileName, 0)
        break;
    end
    
    fullPath = fullfile(pathName, fileName);
    try
        rawImg = imread(fullPath);
    catch
        disp('Lỗi đọc ảnh.'); continue;
    end
    
    % Nhận diện khuôn mặt
    bboxes = step(faceDetector, rawImg);
    
    if ~isempty(bboxes)
        [~, idx] = max(bboxes(:,3));
        faceBox = bboxes(idx, :);
        faceBox = faceBox + [-10 -10 20 20];
        faceBox(1) = max(faceBox(1), 1);
        faceBox(2) = max(faceBox(2), 1);
        faceBox(3) = min(faceBox(3), size(rawImg, 2) - faceBox(1));
        faceBox(4) = min(faceBox(4), size(rawImg, 1) - faceBox(2));
        
        imgToPredict = imcrop(rawImg, faceBox);
    else
        imgToPredict = rawImg;
    end
    
    % Dự đoán
    % Resize về 224x224
    imgResized = imresize(imgToPredict, inputSize);
    
    % Đổi ảnh xám qua ảnh RGB
    if size(imgResized, 3) == 1
        imgResized = cat(3, imgResized, imgResized, imgResized);
    end
    
    [label, scores] = classify(myNet, imgResized);
    maxScore = max(scores);
    finalName = char(label); 
    
    % Hiển thị kết quả
    figure('Name', 'Ket Qua', 'NumberTitle', 'off', 'Color', 'white');
    
    imshow(rawImg);
    
    if maxScore > 0.8
        txtColor = 'blue'; % Tin cậy cao -> Xanh
    elseif maxScore > 0.5
        txtColor = [0.85 0.33 0.1]; % Cam
    else
        txtColor = 'red'; % Thấp -> Đỏ
    end

    titleString = sprintf('%s - Độ tin cậy: %.2f%%', finalName, maxScore*100);
    
    title(titleString, 'FontSize', 16, 'FontWeight', 'bold', 'Color', txtColor);
       
    disp(['File: ', fileName, ' -> ', finalName, ' (', num2str(maxScore*100), '%)']);
end