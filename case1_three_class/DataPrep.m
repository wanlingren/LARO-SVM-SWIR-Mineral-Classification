% 清空环境
clear; clc;

% 1. 读取数据 (假设csv文件在当前路径)
% 注意：请根据实际文件名修改
opts = detectImportOptions('高岭石类.xlsx');
T_kao = readtable('高岭石类.xlsx', opts);

opts = detectImportOptions('明矾石alunite.xlsx');
T_alu = readtable('明矾石alunite.xlsx', opts);

opts = detectImportOptions('云母类mica.xlsx');
T_mica = readtable('云母类mica.xlsx', opts);

% 2. 提取波长 (第一列) 并找到公共波长
w_kao = T_kao{:, 1}; % 假设第一列是波长
w_alu = T_alu{:, 1};
w_mica = T_mica{:, 1};

% 去除NaN
w_kao = w_kao(~isnan(w_kao));
w_alu = w_alu(~isnan(w_alu));
w_mica = w_mica(~isnan(w_mica));

% 取交集 (公共波段)
common_w = intersect(intersect(w_kao, w_alu), w_mica);
fprintf('公共波长点数: %d\n', length(common_w));

% 3. 数据对齐函数 (Local function logic)
function [data_matrix] = extract_data(T, common_w)
    % 找到对应波长的行索引
    [~, idx] = ismember(common_w, T{:,1});
    % 提取这些行，并去除第一列(波长列)，转置为 (样本 x 特征)
    raw = T{idx, 2:end};
    data_matrix = raw'; % 转置
end

X_kao = extract_data(T_kao, common_w);
X_alu = extract_data(T_alu, common_w);
X_mica = extract_data(T_mica, common_w);

% 4. 构建标签 (Label)
% 1: 高岭石, 2: 明矾石, 3: 云母
Y_kao = ones(size(X_kao, 1), 1) * 1;
Y_alu = ones(size(X_alu, 1), 1) * 2;
Y_mica = ones(size(X_mica, 1), 1) * 3;

% 5. 合并数据
X = [X_kao; X_alu; X_mica];
Y = [Y_kao; Y_alu; Y_mica];

% 6. 数据标准化 (Z-score)
% SVM对尺度非常敏感，必须标准化
[X_norm, mu, sigma] = zscore(X);

% 7. 划分训练集和测试集 (70% 训练, 30% 测试)
cv = cvpartition(Y, 'HoldOut', 0.2);
X_train = X_norm(training(cv), :);
Y_train = Y(training(cv), :);
X_test = X_norm(test(cv), :);
Y_test = Y(test(cv), :);

% 保存处理好的数据
save('MineralData.mat', 'X_train', 'Y_train', 'X_test', 'Y_test', 'mu', 'sigma');
fprintf('数据预处理完成，已保存为 MineralData.mat\n');