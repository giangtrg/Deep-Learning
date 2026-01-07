%% 1. CẤU HÌNH & LOAD DỮ LIỆU
clc; clear; close all;

% Thư mục chứa ảnh
datasetFolder = 'DuLieu'; 

if ~exist(datasetFolder, 'dir')
    error('Không tìm thấy thư mục DuLieu!');
end

% Load dữ liệu
imds = imageDatastore(datasetFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Chia dữ liệu: 70% Train, 30% Validation
[imdsTrain, imdsValidation] = splitEachLabel(imds, 0.7, 'randomized');

% Đếm số lớp
numClasses = numel(categories(imdsTrain.Labels));
disp(['Đang train cho ', num2str(numClasses), ' người.']);

%% 2. LOAD RESNET-18 
% Tải mạng RESNET-18
net = resnet18;
lgraph = layerGraph(net);

inputSize = net.Layers(1).InputSize; % ResNet-18 dùng ảnh 224x224

% Chỉ tập trung train lớp cuối 
layers = lgraph.Layers;
for i = 1:numel(layers)
    layer = layers(i);
    if isprop(layer, 'WeightLearnRateFactor')
        % Tạo một bản sao của lớp hiện tại
        newLayer = layer;
        
        % Đóng băng
        newLayer.WeightLearnRateFactor = 0;
        newLayer.BiasLearnRateFactor = 0;
        
        % Thay thế lớp cũ trong đồ thị bằng lớp mới đã sửa
        lgraph = replaceLayer(lgraph, layer.Name, newLayer);
    end
end
disp('-> Đã đóng băng toàn bộ mạng (Giữ nguyên trí tuệ của ResNet).');

% Thay thế lớp cuối cùng
newFCLayer = fullyConnectedLayer(numClasses, ...
    'Name', 'new_fc', ...
    'WeightLearnRateFactor', 20, ... % Tốc độ học cực cao cho lớp này
    'BiasLearnRateFactor', 20); 

newClassLayer = classificationLayer('Name', 'new_classoutput');

lgraph = replaceLayer(lgraph, 'fc1000', newFCLayer);
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', newClassLayer);

%% 3. Tăng cường dữ liệu
augmenter = imageDataAugmenter( ...
    'RandXReflection', true, ...       % Lật ảnh
    'RandXTranslation', [-20 20], ...  % Dịch trái phải
    'RandYTranslation', [-20 20], ...  % Dịch lên xuống
    'RandRotation', [-30 30], ...      % Xoay nghiêng
    'RandScale', [0.7 1.4], ...        % Zoom ra xa và Zoom cận mặt
    'RandXShear', [-5 5], ...          % Kéo nghiêng ảnh theo chiều ngang
    'RandYShear', [-5 5]);             % Kéo nghiêng ảnh theo chiều dọc

% Resize về 224x224
augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, ...
    'DataAugmentation', augmenter, 'ColorPreprocessing', 'gray2rgb');

augVal = augmentedImageDatastore(inputSize(1:2), imdsValidation, ...
    'ColorPreprocessing', 'gray2rgb');

%% 4. HUẤN LUYỆN
options = trainingOptions('sgdm', ...
    'MiniBatchSize', 16, ...
    'MaxEpochs', 40, ...             % Chỉ cần 15 epoch là đủ
    'InitialLearnRate', 0.001, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augVal, ...
    'ValidationFrequency', 5, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

disp('Bắt đầu train ResNet-18...');
myNet = trainNetwork(augTrain, lgraph, options);

save('Model_ResNet18.mat', 'myNet');
disp('XONG! Đã lưu Model_ResNet18.mat');
%% 5. ĐÁNH GIÁ VÀ VẼ MA TRẬN NHẦM LẪN
disp('Đang tính toán kết quả trên tập Validation...');

% Dùng mạng vừa train để dự đoán lại tập Validation
[YPred, scores] = classify(myNet, augVal);

% Lấy nhãn thực tế
YValidation = imdsValidation.Labels;

% Tính độ chính xác tổng thể
accuracy = mean(YPred == YValidation);
disp(['Validation Accuracy: ', num2str(accuracy * 100), '%']);

% Vẽ Ma trận nhầm lẫn
figure('Name', 'Confusion Matrix', 'NumberTitle', 'off');
cm = confusionchart(YValidation, YPred);
cm.Title = ['Ma Trận Nhầm Lẫn - Accuracy: ', num2str(accuracy * 100, '%.2f'), '%'];
cm.ColumnSummary = 'column-normalized';
cm.RowSummary = 'row-normalized';
