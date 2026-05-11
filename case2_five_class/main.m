%% ========================================================================
%  矿物光谱五分类SVM分析系统 - 多算法优化对比版（严谨修正版）
%  修复内容：
%  1. 修复数据泄露：先划分数据集，再使用训练集参数标准化测试集
%  2. 修复评估噪声：使用固定的CV折叠，确保适应度函数稳定
%  3. 优化读取速度：使用 readmatrix 替代 xlsread
%  ========================================================================
clear; clc; close all;

%% 1. 参数设置
% 定义4个波长区间
wavelength_ranges = [
    1340, 1500;  % 区间1
    1700, 1800;  % 区间2
    1840, 1940;  % 区间3
    2100, 2240   % 区间4
];

% 生成完整波长数组（间隔2nm）
wavelengths = [];
for i = 1:size(wavelength_ranges, 1)
    range_wl = wavelength_ranges(i,1):2:wavelength_ranges(i,2);
    wavelengths = [wavelengths, range_wl];
end

% 矿物类型定义
mineral_files = {
    '白云母muscovite.xlsx', '白云母';
    '地开石dickite.xlsx', '地开石';
    '高岭石kaolinite.xlsx', '高岭石';
    '明矾石alunite.xlsx', '明矾石';
    '伊利石illite.xlsx', '伊利石'
};
num_classes = size(mineral_files, 1);
class_names = mineral_files(:, 2);

%% 2. 数据读取 (优化版)
fprintf('正在读取光谱数据...\n');
X_all = [];  % 特征矩阵
y_all = [];  % 标签向量

for i = 1:num_classes
    filename = mineral_files{i, 1};
    mineral_name = mineral_files{i, 2};
    
    try
        % 使用 readmatrix 读取数据，假设第一行为表头可能需要跳过，或者全是数据
        % 这里假设格式标准，直接读取
        raw_data = readmatrix(filename);
        
        % 提取波长列（第一列）和样本数据（第二列开始）
        file_wavelengths = raw_data(:, 1);
        spectra = raw_data(:, 2:end);  % 每一列是一个样本的光谱
        
        % 找到目标波长的索引
        [~, wl_indices] = ismember(wavelengths, file_wavelengths);
        wl_indices = wl_indices(wl_indices > 0);  % 移除未找到的波长
        
        if isempty(wl_indices)
            warning('文件 %s 中未找到匹配波长，跳过。', filename);
            continue;
        end
        
        % 提取对应波长的光谱数据
        spectra_selected = spectra(wl_indices, :)';  % 转置：每行是一个样本
        
        % 添加到总数据集
        num_samples = size(spectra_selected, 1);
        X_all = [X_all; spectra_selected];
        y_all = [y_all; repmat(i, num_samples, 1)];
        
        fprintf('  %s: %d 个样本，%d 个特征\n', mineral_name, num_samples, length(wl_indices));
        
    catch ME
        fprintf('  读取文件 %s 失败: %s\n', filename, ME.message);
    end
end
fprintf('总样本数: %d，特征数: %d\n\n', size(X_all, 1), size(X_all, 2));

%% 3. 数据划分与标准化 (关键修复：防止数据泄露)
fprintf('正在划分数据集并进行标准化...\n');
rng(42);  % 设置随机种子保证可重复性

% 3.1 先划分训练集和测试集
cv_partition = cvpartition(y_all, 'HoldOut', 0.2);

X_train_raw = X_all(training(cv_partition), :);
y_train = y_all(training(cv_partition));

X_test_raw = X_all(test(cv_partition), :);
y_test = y_all(test(cv_partition));

% 3.2 仅根据训练集计算均值和标准差
[X_train, mu, sigma] = zscore(X_train_raw);

% 3.3 使用训练集的参数标准化测试集
% 注意：sigma中可能存在0（如果某特征值完全相同），需要处理除以0的情况
sigma(sigma == 0) = 1; 
X_test = (X_test_raw - mu) ./ sigma;

fprintf('标准化完成！(已使用训练集统计量处理测试集)\n');
fprintf('训练集样本数: %d\n', size(X_train, 1));
fprintf('测试集样本数: %d\n\n', size(X_test, 1));

%% 4. 多算法优化SVM超参数对比
fprintf('========================================\n');
fprintf('开始使用四种算法优化SVM超参数\n');
fprintf('========================================\n\n');

% 优化参数设置（针对254维特征调整）
N = 30;              % 种群大小
Max_iter = 300;       % 最大迭代次数
dim = 2;             % 优化维度：[log10(C), log10(gamma)]

% 参数范围 - 针对254维特征优化
lb = [-1, -4];       % C: [0.1, 1000], gamma: [0.0001, 10]
ub = [3, 3];

fprintf('优化参数设置:\n');
fprintf('  种群大小: %d\n', N);
fprintf('  最大迭代次数: %d\n', Max_iter);
fprintf('  C范围: [%.2f, %.2f]\n', 10^lb(1), 10^ub(1));
fprintf('  gamma范围: [%.4f, %.2f]\n\n', 10^lb(2), 10^ub(2));

% --- 关键修复：生成固定的交叉验证分区 ---
% 确保所有算法优化时面对的是同一个"考卷"，减少随机噪声影响
cv_fixed = cvpartition(y_train, 'KFold', 5);

% 定义适应度函数，传入固定的 cv_fixed
fitness_func = @(params) svm_fitness_fixed(params, X_train, y_train, num_classes, cv_fixed);

% 存储四种算法的结果
algorithms = {'LARO', 'GWO', 'ARO', 'PSO'};
num_algos = length(algorithms);
results_all = struct();
for i = 1:num_algos
    results_all.(algorithms{i}) = struct();
end

%% 启动并行计算池
fprintf('检查并行计算环境...\n');
delete(gcp('nocreate')); % 先清除旧的
try
    parpool; % 开启并行池
    fprintf('并行计算池已启动！\n\n');
catch
    fprintf('并行计算池启动失败或已存在，将尝试直接运行\n\n');
end

%% 运行四种优化算法（并行执行）
fprintf('========================================\n');
fprintf('开始运行四种优化算法...\n');
fprintf('========================================\n\n');

% 预分配结果数组
Best_scores = zeros(1, num_algos);
Best_positions = zeros(num_algos, dim);
Convergence_curves = zeros(num_algos, Max_iter);
opt_times = zeros(1, num_algos);

% 使用 parfor 并行运行不同算法
parfor algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    fprintf('开始运行 %s 算法...\n', algo_name);
    
    t_start = tic;
    % 注意：这里假设你的工作目录下有 LARO.m, GWO.m 等函数文件
    switch algo_name
        case 'LARO'
            [Best_score, Best_pos, Convergence_curve] = LARO(N, Max_iter, lb, ub, dim, fitness_func);
        case 'GWO'
            [Best_score, Best_pos, Convergence_curve] = GWO(N, Max_iter, lb, ub, dim, fitness_func);
        case 'ARO'
            [Best_score, Best_pos, Convergence_curve] = ARO(N, Max_iter, lb, ub, dim, fitness_func);
        case 'PSO'
            [Best_score, Best_pos, Convergence_curve] = PSO(N, Max_iter, lb, ub, dim, fitness_func);
        otherwise
            % 防止报错，提供默认值
            Best_score = 0; Best_pos = [0,0]; Convergence_curve = zeros(1, Max_iter);
    end
    opt_time = toc(t_start);
    
    % 保存到临时变量
    Best_scores(algo_idx) = Best_score;
    Best_positions(algo_idx, :) = Best_pos;
    Convergence_curves(algo_idx, :) = Convergence_curve;
    opt_times(algo_idx) = opt_time;
    
    fprintf('%s 优化完成！耗时: %.2f 秒\n', algo_name, opt_time);
end

fprintf('\n所有算法优化完成！\n\n');

% 整理结果到结构体
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    
    optimal_C = 10^Best_positions(algo_idx, 1);
    optimal_gamma = 10^Best_positions(algo_idx, 2);
    % 适应度函数返回的是负准确率，这里取反
    optimal_accuracy = -Best_scores(algo_idx);
    
    results_all.(algo_name).optimal_C = optimal_C;
    results_all.(algo_name).optimal_gamma = optimal_gamma;
    results_all.(algo_name).cv_accuracy = optimal_accuracy;
    results_all.(algo_name).convergence_curve = Convergence_curves(algo_idx, :);
    results_all.(algo_name).optimization_time = opt_times(algo_idx);
    
    fprintf('%s: C=%.4f, gamma=%.4f, CV准确率=%.2f%%, 耗时=%.2fs\n', ...
            algo_name, optimal_C, optimal_gamma, optimal_accuracy*100, opt_times(algo_idx));
end

%% 6. 使用每种算法优化的参数训练模型并测试
fprintf('\n========================================\n');
fprintf('训练各算法优化的模型并测试\n');
fprintf('========================================\n\n');

for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    
    % 创建SVM模板
    t = templateSVM('KernelFunction', 'rbf', ...
                    'BoxConstraint', results_all.(algo_name).optimal_C, ...
                    'KernelScale', results_all.(algo_name).optimal_gamma);
    
    % 训练模型 (使用全量训练集)
    svm_model = fitcecoc(X_train, y_train, 'Learners', t, ...
                        'ClassNames', 1:num_classes);
    
    % 测试集预测
    [y_pred, scores] = predict(svm_model, X_test);
    test_accuracy = sum(y_pred == y_test) / length(y_test);
    
    % 计算混淆矩阵和性能指标
    conf_matrix = confusionmat(y_test, y_pred);
    
    precision = zeros(num_classes, 1);
    recall = zeros(num_classes, 1);
    f1_score = zeros(num_classes, 1);
    
    for i = 1:num_classes
        TP = conf_matrix(i, i);
        FP = sum(conf_matrix(:, i)) - TP;
        FN = sum(conf_matrix(i, :)) - TP;
        
        if (TP + FP) > 0
            precision(i) = TP / (TP + FP);
        else
            precision(i) = 0;
        end
        
        if (TP + FN) > 0
            recall(i) = TP / (TP + FN);
        else
            recall(i) = 0;
        end
        
        if (precision(i) + recall(i)) > 0
            f1_score(i) = 2 * (precision(i) * recall(i)) / (precision(i) + recall(i));
        else
            f1_score(i) = 0;
        end
    end
    
    % 保存到结构体
    results_all.(algo_name).svm_model = svm_model;
    results_all.(algo_name).test_accuracy = test_accuracy;
    results_all.(algo_name).conf_matrix = conf_matrix;
    results_all.(algo_name).precision = precision;
    results_all.(algo_name).recall = recall;
    results_all.(algo_name).f1_score = f1_score;
    results_all.(algo_name).scores = scores;
    results_all.(algo_name).y_pred = y_pred;
    
    fprintf('%s - 测试集准确率: %.2f%%\n', algo_name, test_accuracy*100);
end

%% 7. 默认参数模型（对比基准）
fprintf('\n训练默认参数SVM模型（对比基准）...\n');
t_default = templateSVM('KernelFunction', 'rbf', ...
                        'BoxConstraint', 1, ...
                        'KernelScale', 'auto');
svm_model_default = fitcecoc(X_train, y_train, 'Learners', t_default, ...
                             'ClassNames', 1:num_classes);
y_pred_default = predict(svm_model_default, X_test);
test_accuracy_default = sum(y_pred_default == y_test) / length(y_test);
fprintf('默认参数测试集准确率: %.2f%%\n\n', test_accuracy_default*100);

%% ========================================================================
%% 8. 可视化部分 - 多算法对比 (保持不变)
%% ========================================================================
colors_algo = [0.2 0.4 0.8;   % LARO - 蓝色
               0.8 0.2 0.2;   % GWO - 红色
               0.2 0.8 0.2;   % ARO - 绿色
               0.8 0.6 0.2];  % PSO - 橙色

%% 图1: 四种算法收敛曲线对比
figure('Position', [100, 100, 1200, 700]);
hold on;
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    conv_curve = -results_all.(algo_name).convergence_curve;
    plot(1:Max_iter, conv_curve, 'LineWidth', 2.5, ...
         'Color', colors_algo(algo_idx,:), ...
         'DisplayName', algo_name);
end
xlabel('迭代次数', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('交叉验证准确率', 'FontSize', 14, 'FontWeight', 'bold');
title('四种优化算法收敛曲线对比', 'FontSize', 16, 'FontWeight', 'bold');
legend('Location', 'southeast', 'FontSize', 12);
grid on;
set(gca, 'FontSize', 12);
hold off;

%% 图2: 测试集准确率对比
figure('Position', [100, 100, 1000, 600]);
test_accs = [test_accuracy_default];
labels_acc = {'默认参数'};
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    test_accs = [test_accs, results_all.(algo_name).test_accuracy];
    labels_acc = [labels_acc, algo_name];
end
bar_colors = [0.5 0.5 0.5; colors_algo];
b = bar(test_accs * 100);
b.FaceColor = 'flat';
for i = 1:length(test_accs)
    b.CData(i,:) = bar_colors(i,:);
end
set(gca, 'XTickLabel', labels_acc, 'FontSize', 12);
ylabel('准确率 (%)', 'FontSize', 14, 'FontWeight', 'bold');
title('不同优化算法测试集准确率对比', 'FontSize', 16, 'FontWeight', 'bold');
ylim([0, 110]);
grid on;
% 添加数值标签
xtips = b.XEndPoints;
ytips = b.YEndPoints;
labels = string(round(test_accs * 100, 2)) + "%";
text(xtips, ytips, labels, 'HorizontalAlignment', 'center', ...
     'VerticalAlignment', 'bottom', 'FontSize', 11, 'FontWeight', 'bold');

%% 图3: 优化参数对比（C和gamma）
figure('Position', [100, 100, 1200, 500]);
subplot(1,2,1);
C_values = [];
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    C_values = [C_values, results_all.(algo_name).optimal_C];
end
b1 = bar(C_values);
b1.FaceColor = 'flat';
for i = 1:num_algos
    b1.CData(i,:) = colors_algo(i,:);
end
set(gca, 'XTickLabel', algorithms, 'FontSize', 11);
ylabel('C值', 'FontSize', 13, 'FontWeight', 'bold');
title('优化得到的C参数对比', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
subplot(1,2,2);
gamma_values = [];
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    gamma_values = [gamma_values, results_all.(algo_name).optimal_gamma];
end
b2 = bar(gamma_values);
b2.FaceColor = 'flat';
for i = 1:num_algos
    b2.CData(i,:) = colors_algo(i,:);
end
set(gca, 'XTickLabel', algorithms, 'FontSize', 11);
ylabel('Gamma值', 'FontSize', 13, 'FontWeight', 'bold');
title('优化得到的Gamma参数对比', 'FontSize', 14, 'FontWeight', 'bold');
grid on;

%% 图4: 优化时间对比
figure('Position', [100, 100, 800, 600]);
opt_times_plot = [];
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    opt_times_plot = [opt_times_plot, results_all.(algo_name).optimization_time];
end
b3 = bar(opt_times_plot);
b3.FaceColor = 'flat';
for i = 1:num_algos
    b3.CData(i,:) = colors_algo(i,:);
end
set(gca, 'XTickLabel', algorithms, 'FontSize', 12);
ylabel('优化时间 (秒)', 'FontSize', 14, 'FontWeight', 'bold');
title('各算法优化耗时对比', 'FontSize', 16, 'FontWeight', 'bold');
grid on;
% 添加数值标签
xtips = b3.XEndPoints;
ytips = b3.YEndPoints;
labels = string(round(opt_times_plot, 2)) + "s";
text(xtips, ytips, labels, 'HorizontalAlignment', 'center', ...
     'VerticalAlignment', 'bottom', 'FontSize', 11, 'FontWeight', 'bold');

%% 图5: 综合性能雷达图 (修正版)
figure('Position', [100, 100, 800, 800]);
% 准备数据（归一化到0.1-1区间，防止重叠）
metrics = zeros(num_algos, 4);
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    metrics(algo_idx, 1) = results_all.(algo_name).test_accuracy;
    metrics(algo_idx, 2) = results_all.(algo_name).cv_accuracy;
    % 优化速度归一化：时间越短越好，取倒数或补数
    metrics(algo_idx, 3) = 1 - (results_all.(algo_name).optimization_time / (max(opt_times)+1)); 
    metrics(algo_idx, 4) = mean(results_all.(algo_name).f1_score);
end

% 简单的归一化处理用于绘图
metrics_norm = normalize(metrics, 1, 'range'); 

theta = linspace(0, 2*pi, 5); % 4个指标，5个点闭合
metric_labels = {'测试准确率', 'CV准确率', '计算效率', '平均F1'};

% 必须先画第一个 polarplot 创建极坐标区，再 hold on
p_handles = [];
colors_line = lines(num_algos); % 获取不同颜色

% 创建极坐标轴
pax = polaraxes;
hold(pax, 'on');

for algo_idx = 1:num_algos
    % 为了雷达图闭合，需要在末尾重复第一个点
    values = [metrics_norm(algo_idx, :), metrics_norm(algo_idx, 1)];
    
    h = polarplot(pax, theta, values, 'LineWidth', 2, ...
              'Color', colors_algo(algo_idx,:), ...
              'DisplayName', algorithms{algo_idx});
    p_handles = [p_handles, h];
end

% 设置刻度和标签
pax.ThetaTick = rad2deg(theta(1:4));
pax.ThetaTickLabel = metric_labels;
title('四种算法综合性能雷达图 (归一化数据)', 'FontSize', 16, 'FontWeight', 'bold');
legend(p_handles, 'Location', 'best', 'FontSize', 12);
grid on;
hold off;

%% 图6: 最佳算法的详细分析
% 选择测试准确率最高的算法
test_accs_only = [];
for algo_idx = 1:num_algos
    test_accs_only = [test_accs_only, results_all.(algorithms{algo_idx}).test_accuracy];
end
[~, best_idx] = max(test_accs_only);
best_algo = algorithms{best_idx};
fprintf('\n最佳算法: %s (测试准确率: %.2f%%)\n', best_algo, ...
        results_all.(best_algo).test_accuracy*100);

% 混淆矩阵
figure('Position', [100, 100, 800, 700]);
confusionchart(results_all.(best_algo).conf_matrix, class_names, ...
               'Title', sprintf('%s算法优化后混淆矩阵', best_algo), ...
               'FontSize', 12);

% 性能指标柱状图
figure('Position', [100, 100, 1000, 600]);
metrics_best = [results_all.(best_algo).precision, ...
                results_all.(best_algo).recall, ...
                results_all.(best_algo).f1_score];
bar_handle = bar(metrics_best);
set(gca, 'XTickLabel', class_names, 'FontSize', 11);
xlabel('矿物类别', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('分数', 'FontSize', 14, 'FontWeight', 'bold');
title(sprintf('%s算法优化后各类别性能指标', best_algo), ...
      'FontSize', 16, 'FontWeight', 'bold');
legend({'精确率', '召回率', 'F1分数'}, 'Location', 'best', 'FontSize', 12);
ylim([0, 1.1]);
grid on;

%% 图7: 算法性能对比表格
figure('Position', [100, 100, 1200, 400]);
axis off;
% 创建表格数据
table_data = cell(num_algos + 1, 6);
table_data{1,1} = '算法';
table_data{1,2} = '最优C';
table_data{1,3} = '最优Gamma';
table_data{1,4} = 'CV准确率(%)';
table_data{1,5} = '测试准确率(%)';
table_data{1,6} = '优化时间(s)';
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    table_data{algo_idx+1, 1} = algo_name;
    table_data{algo_idx+1, 2} = sprintf('%.4f', results_all.(algo_name).optimal_C);
    table_data{algo_idx+1, 3} = sprintf('%.4f', results_all.(algo_name).optimal_gamma);
    table_data{algo_idx+1, 4} = sprintf('%.2f', results_all.(algo_name).cv_accuracy*100);
    table_data{algo_idx+1, 5} = sprintf('%.2f', results_all.(algo_name).test_accuracy*100);
    table_data{algo_idx+1, 6} = sprintf('%.2f', results_all.(algo_name).optimization_time);
end
% 显示表格
uitable('Data', table_data(2:end,:), ...
        'ColumnName', table_data(1,:), ...
        'Units', 'Normalized', ...
        'Position', [0.1, 0.1, 0.8, 0.8], ...
        'FontSize', 11);
title('四种优化算法性能对比表', 'FontSize', 16, 'FontWeight', 'bold');

%% ========================================================================
%% 9. 结果保存
%% ========================================================================
fprintf('\n所有图表已生成完成！\n');
save('multi_algorithm_optimization_results_fixed.mat', 'results_all', 'algorithms', ...
     'test_accuracy_default', 'class_names', 'wavelengths');
fprintf('优化结果已保存至: multi_algorithm_optimization_results_fixed.mat\n\n');

%% 最终总结
fprintf('========================================\n');
fprintf('     四种算法优化结果对比总结\n');
fprintf('========================================\n\n');
fprintf('默认参数测试准确率: %.2f%%\n\n', test_accuracy_default*100);
for algo_idx = 1:num_algos
    algo_name = algorithms{algo_idx};
    fprintf('%s算法:\n', algo_name);
    fprintf('  最优C: %.4f\n', results_all.(algo_name).optimal_C);
    fprintf('  最优Gamma: %.4f\n', results_all.(algo_name).optimal_gamma);
    fprintf('  交叉验证准确率: %.2f%%\n', results_all.(algo_name).cv_accuracy*100);
    fprintf('  测试集准确率: %.2f%%\n', results_all.(algo_name).test_accuracy*100);
    fprintf('  优化耗时: %.2f秒\n', results_all.(algo_name).optimization_time);
    if isfield(results_all.(algo_name), 'test_accuracy')
         fprintf('  准确率提升: %.2f个百分点\n\n', ...
            (results_all.(algo_name).test_accuracy - test_accuracy_default)*100);
    end
end
fprintf('最佳算法: %s\n', best_algo);
fprintf('最佳算法测试准确率: %.2f%%\n', results_all.(best_algo).test_accuracy*100);
fprintf('相比默认参数提升: %.2f个百分点\n', ...
        (results_all.(best_algo).test_accuracy - test_accuracy_default)*100);
fprintf('========================================\n');
fprintf('程序执行完毕！\n');

%% ========================================================================
%% 辅助函数 (修正版)
%% ========================================================================
function fitness = svm_fitness_fixed(params, X, y, num_classes, cv_fixed)
    % SVM适应度函数（基于主程序传入的固定CV分区）
    % params: [log10(C), log10(gamma)]
    
    C = 10^params(1);
    gamma = 10^params(2);
    
    % 参数安全限制
    if C > 1e4, C = 1e4; end
    if C < 1e-2, C = 1e-2; end
    if gamma > 100, gamma = 100; end
    
    % SVM模板
    t = templateSVM('KernelFunction', 'rbf', ...
                    'BoxConstraint', C, ...
                    'KernelScale', gamma);
    
    try
        % fitcecoc 接收 'CVPartition' 参数，直接使用预定义好的 cv_fixed
        % 这确保了每次评估都使用完全相同的训练/验证集划分
        % 'Learners', t 传入SVM参数
        Mdl = fitcecoc(X, y, 'Learners', t, ...
                       'ClassNames', 1:num_classes, ...
                       'CVPartition', cv_fixed);
        
        % kfoldLoss 返回的是分类误差率 (0-1)
        error_rate = kfoldLoss(Mdl);
        accuracy = 1 - error_rate;
        
    catch
        % 捕捉可能的SVM不收敛错误
        accuracy = 0;
    end
    
    % 适应度值 (取负，因为通常优化算法求最小)
    fitness = -accuracy;
end