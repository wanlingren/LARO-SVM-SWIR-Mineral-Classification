%% ========================================================================
%  矿物光谱数据探索性分析 - t-SNE 可视化版
%  功能：
%  1. 绘制纯净版光谱曲线（无竖线）
%  2. 使用 t-SNE 替代 PCA 进行非线性降维可视化 (2D & 3D)
%  注意：t-SNE 计算比 PCA 慢，请耐心等待
%  ========================================================================
clear; clc; close all;

%% 1. 参数与文件设置
mineral_files = {
    '白云母muscovite.xlsx', '白云母';
    '地开石dickite.xlsx', '地开石';
    '高岭石kaolinite.xlsx', '高岭石';
    '明矾石alunite.xlsx', '明矾石';
    '伊利石illite.xlsx', '伊利石'
};
num_classes = size(mineral_files, 1);
class_names = mineral_files(:, 2);

% 定义波长区间 (用于数据提取)
wavelength_ranges = [
    1340, 1500;
    1700, 1800;
    1840, 1940;
    2100, 2240
];

% 生成目标波长点
target_wavelengths = [];
for i = 1:size(wavelength_ranges, 1)
    range_wl = wavelength_ranges(i,1):2:wavelength_ranges(i,2);
    target_wavelengths = [target_wavelengths, range_wl];
end

%% 2. 读取原始数据
fprintf('正在读取原始Excel文件...\n');
X_all = [];
y_all = [];

for i = 1:num_classes
    filename = mineral_files{i, 1};
    try
        raw_data = readmatrix(filename);
        file_wavelengths = raw_data(:, 1);
        spectra = raw_data(:, 2:end);
        
        [~, wl_indices] = ismember(target_wavelengths, file_wavelengths);
        wl_indices = wl_indices(wl_indices > 0);
        
        if isempty(wl_indices), continue; end
        
        spectra_selected = spectra(wl_indices, :)';
        X_all = [X_all; spectra_selected];
        y_all = [y_all; repmat(i, size(spectra_selected, 1), 1)];
        fprintf('  已加载: %s\n', mineral_files{i, 2});
    catch
        warning('无法读取文件: %s', filename);
    end
end
colors = lines(num_classes); 

%% ========================================================================
%% 图表 1: 平均光谱曲线 (纯净版)
%% ========================================================================
fprintf('正在绘制光谱曲线...\n');
figure('Name', '矿物平均光谱曲线', 'Color', 'w', 'Position', [100, 100, 1000, 600]);
hold on; box on;

line_handles = []; 

for i = 1:num_classes
    idx = (y_all == i);
    X_curr = X_all(idx, :);
    mu = mean(X_curr, 1);
    sigma = std(X_curr, 0, 1);
    
    x_axis = target_wavelengths;
    x_fill = [x_axis, fliplr(x_axis)];
    y_fill = [mu + sigma, fliplr(mu - sigma)];
    
    fill(x_fill, y_fill, colors(i,:), 'FaceAlpha', 0.2, 'EdgeColor', 'none', ...
         'HandleVisibility', 'off');
    
    h = plot(x_axis, mu, 'Color', colors(i,:), 'LineWidth', 2, 'DisplayName', class_names{i});
    line_handles = [line_handles, h];
end

xlabel('波长 (nm)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('反射率 / 吸光度', 'FontSize', 12, 'FontWeight', 'bold');
title('五种矿物的平均光谱特征', 'FontSize', 14, 'FontWeight', 'bold');
legend(line_handles, class_names, 'Location', 'Best', 'FontSize', 11);
grid on;

%% ========================================================================
%% t-SNE 计算 (替代 PCA)
%% ========================================================================
fprintf('正在进行数据标准化...\n');
X_norm = zscore(X_all); % t-SNE前通常建议标准化

fprintf('正在计算 t-SNE (2D)...这可能需要一点时间...\n');
% 设置随机种子以保证结果可重复
rng(42); 
% 计算2维 t-SNE
% Perplexity (困惑度): 默认30，通常在5-50之间。如果样本很少(<50)，建议改小。
tsne_2d = tsne(X_norm, 'NumDimensions', 2, 'Perplexity', 30, 'Algorithm', 'barneshut');

fprintf('正在计算 t-SNE (3D)...这可能需要一点时间...\n');
rng(42);
% 计算3维 t-SNE
tsne_3d = tsne(X_norm, 'NumDimensions', 3, 'Perplexity', 30, 'Algorithm', 'barneshut');

%% ========================================================================
%% 图表 2: t-SNE 2D 散点图
%% ========================================================================
figure('Name', 't-SNE 2D分析', 'Color', 'w', 'Position', [150, 150, 700, 600]);
hold on; box on;
for i = 1:num_classes
    idx = (y_all == i);
    scatter(tsne_2d(idx, 1), tsne_2d(idx, 2), 60, colors(i,:), 'filled', ...
            'MarkerEdgeColor', 'k', 'MarkerFaceAlpha', 0.7, 'DisplayName', class_names{i});
end
xlabel('t-SNE Dimension 1', 'FontSize', 12);
ylabel('t-SNE Dimension 2', 'FontSize', 12);
title('t-SNE 二维流形分布', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
legend('Location', 'Best');

%% ========================================================================
%% 图表 3: t-SNE 3D 散点图
%% ========================================================================
figure('Name', 't-SNE 3D分析', 'Color', 'w', 'Position', [860, 150, 700, 600]);
hold on; grid on;
for i = 1:num_classes
    idx = (y_all == i);
    scatter3(tsne_3d(idx, 1), tsne_3d(idx, 2), tsne_3d(idx, 3), 60, colors(i,:), 'filled', ...
             'MarkerEdgeColor', 'k', 'MarkerFaceAlpha', 0.7, 'DisplayName', class_names{i});
end
xlabel('Dim 1', 'FontSize', 11);
ylabel('Dim 2', 'FontSize', 11);
zlabel('Dim 3', 'FontSize', 11);
title('t-SNE 三维空间分布', 'FontSize', 14, 'FontWeight', 'bold');
view(45, 30); 
legend('Location', 'Best');

fprintf('可视化完成！\n');